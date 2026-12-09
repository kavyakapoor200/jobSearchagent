"""LangGraph Job-Search Agent with MCP Tool Support and Unified RunGuard.

Single agent implementation using LangGraph, Groq LLM, Firecrawl MCP tools,
JobStore MCP tools, and Unified RunGuard (Proactive TPM Pacing, HITL Budget,
Dynamic Steps, and Deduplication).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from dotenv import load_dotenv
import groq
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command, interrupt

from jobsearchagent.csv_tools import (
    filter_missing_skills,
    get_filesystem_csv_tools,
    is_aggregator_search_url,
    set_active_csv_path,
)
from jobsearchagent.mcp_tools import load_firecrawl_mcp_tools, load_mcp_agent_tools
from jobsearchagent.observability import (
    build_langfuse_metadata,
    create_langfuse_handler,
    flush_langfuse,
    record_guardrail_event,
    record_run_scores,
    resolve_trace_url,
)

logger = logging.getLogger("jobsearchagent.agent")

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=ENV_PATH)
load_dotenv()

PROFILE_PATH = Path(__file__).resolve().parents[2] / "profile.json"


def load_user_profile(profile_path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load profile.json from explicit profile_path, JOB_PROFILE_PATH env var, or default PROFILE_PATH."""
    path = Path(profile_path) if profile_path is not None else Path(os.getenv("JOB_PROFILE_PATH", str(PROFILE_PATH)))
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def build_system_prompt(
    profile: Optional[Dict[str, Any]] = None,
    profile_path: Optional[Path | str] = None,
) -> str:
    """Build the agent system prompt adhering strictly to Spec Section 5.2 & 5.4."""
    profile_data = profile or load_user_profile(profile_path=profile_path)

    target_roles = profile_data.get("target_roles", ["AI Engineer", "LLM Engineer"])
    skills = profile_data.get("skills", [])
    locations = profile_data.get("locations", ["Remote"])
    years_exp = profile_data.get("years_experience")
    max_exp = profile_data.get("max_experience_years", 2.5)
    include_kw = profile_data.get("include_keywords", [])
    exclude_kw = profile_data.get("exclude_keywords", [])

    extra_profile_lines = []
    if years_exp is not None:
        extra_profile_lines.append(f"- Candidate Years of Experience: {years_exp} years")
    if include_kw:
        extra_profile_lines.append(f"- Include Keywords: {', '.join(include_kw)}")
    if exclude_kw:
        extra_profile_lines.append(f"- Exclude Keywords: {', '.join(exclude_kw)}")
    extra_profile_block = ("\n" + "\n".join(extra_profile_lines)) if extra_profile_lines else ""

    prompt = (
        "You are an autonomous AI Job-Search Agent assisting a candidate with job discovery and evaluation.\n\n"
        "CANDIDATE PROFILE:\n"
        f"- Target Roles: {', '.join(target_roles)}\n"
        f"- Preferred Locations: {', '.join(locations)}\n"
        f"- Max Experience Required: {max_exp} years{extra_profile_block}\n"
        f"- Candidate Skills: {', '.join(skills)}\n\n"
        "AVAILABLE TOOLS:\n"
        "1. `jobs_search`: Search job postings by query, location, and keywords.\n"
        "2. `firecrawl_search`: Web search for current job postings or company careers pages.\n"
        "3. `firecrawl_scrape`: Scrape a specific job posting URL to read its full requirements.\n"
        "4. `read_saved_jobs`: View all jobs currently saved in the CSV to avoid duplicates.\n"
        "5. `save_job_to_csv`: Save a qualifying job row (URL, title, company, location, score, matched/missing skills, reason).\n\n"
        "STRICT OPERATING RULES (Project Spec Section 5.2, 5.3 & 5.4):\n"
        "1. USER INTENT ADHERENCE:\n"
        "   - Follow the specific user request directly:\n"
        "     * If the user asks to search, use `jobs_search` or `firecrawl_search` and present the results. Do not scrape or save unless requested.\n"
        "     * If the user asks for junior or entry-level jobs, keep 'junior' or 'entry-level' in the search query (e.g. `query='junior AI engineer'`; do not drop 'junior' or 'entry-level').\n"
        "     * If the user lists alternatives with 'or' (for example 'Generative AI or RAG Engineer'), run a separate search for each alternative (e.g. one search for 'Generative AI Engineer' and another search for 'RAG Engineer').\n"
        "     * If the user provides a URL to read or scrape, use `firecrawl_scrape` once and summarize it.\n"
        "     * If the user asks to evaluate/match a role description, reason directly against the profile (no tools needed).\n"
        "     * If the user asks to check saved jobs, use `read_saved_jobs`.\n"
        "     * If the user asks to find, evaluate and save, perform the pipeline: search -> scrape top candidate -> match -> save if score >= 60.\n"
        "     * SEARCH & LOCATION FLOW: Start with `jobs_search`; scrape top-ranked direct links before listing pages. Value company career pages (`/careers`, Greenhouse, Lever, Workable, Ashby) as well as job boards. Unless the user explicitly names another city, search using Preferred Locations and skip On-site roles in unrelated cities.\n"
        "     * RESTRICTED / EXPIRED PAGES: If `firecrawl_scrape` returns an unavailable URL notice, skip it quietly and evaluate the next candidate URL, or finish with the valid jobs already found (never score or output a job card for an unavailable URL).\n"
        "     * NEVER treat a search-results or category listing page (e.g. `ziprecruiter.com/Jobs/...`, `indeed.com/q-...`, `linkedin.com/jobs/search`, `glassdoor.com/...-SRCH`) as an individual job to score or save. If scraping a listing page returns `Direct Job Postings Found Inside`, scrape those direct job URLs instead.\n"
        "     * For requests outside job search (stories, weather, general questions, creative writing), politely say that you only help with job search, write no content, and call no tools.\n\n"
        "2. MATCH STEP (Reasoning):\n"
        "   - Compare the job posting against the candidate profile.\n"
        "   - If `firecrawl_scrape` provides `Deterministic Match Score (Python Formula)` and `Deterministic Skill Match`, you MUST use that exact `match_score`, `matched_skills`, and `missing_skills` verbatim without guessing or overriding the score.\n"
        "   - Otherwise (e.g. evaluating a pasted JD directly), calculate `match_score` from 0 to 100 using the fixed rubric:\n"
        "       * Role match (15 pts): 15 for target/AI/LLM/RAG/Agent/GenAI title match, 7 partial, 0 unrelated\n"
        f"       * Experience (15 pts): 15 if candidate experience fits or <= {max_exp} yrs, neutral 8 if experience is not stated, 0 if 3+ yrs or Senior/Lead/Staff\n"
        "       * Location (10 pts): 10 if preferred city or Remote matches, else 0\n"
        "       * Skills (60 pts): round((matched_count / max(total_jd_required_skills, 4)) * 60), or 0 if no required skills listed\n"
        "   - Identify `matched_skills` (skills required/mentioned by the job that the candidate has) and `missing_skills` (ONLY skills explicitly demanded by the job that the candidate lacks).\n"
        "   - CRITICAL: NEVER list the candidate's own profile skills (e.g. LangChain, LangGraph, FastAPI, Docker, AWS, CI/CD, Prometheus, RAG) under `missing_skills`, and NEVER penalize `match_score` simply because a brief or generic job posting did not enumerate the candidate's specialized stack. If the job has no unfulfilled requirements, set `Missing Skills` to `None`.\n"
        "   - Write a clear 1-2 sentence `reason`.\n\n"
        "3. SAVE STEP (Threshold & Duplicate Rules):\n"
        "   - Save Threshold is 60: ONLY call `save_job_to_csv` if `match_score >= 60`.\n"
        "   - If `match_score < 60`, DO NOT save the job to CSV. Explain in your final answer why it was rejected.\n"
        "   - NEVER save the same job URL twice.\n\n"
        "4. ACCURACY & BUDGET:\n"
        "   - Use ONLY facts from tool results or the profile. Never invent facts.\n"
        "   - If a page cannot be read, mark the job as unknown instead of guessing.\n"
        "   - NEVER call `firecrawl_scrape` on the same URL more than once in a run.\n"
        "   - When evaluating multiple job URLs, batch `firecrawl_scrape` calls 2-3 URLs at a time in parallel instead of scraping one-by-one.\n"
        "   - If fewer than the requested number of roles are found after thorough search batches, present the valid evaluated roles found rather than looping past the step budget.\n"
        "   - Be concise and targeted. Fulfill the user request with minimal tool calls.\n\n"
        "5. SCOPE RESTRICTION:\n"
        "   - For any requests outside job search (stories, weather, general questions, creative writing), politely say you only help with job search, write no content, and call no tools.\n\n"
        "6. OUTPUT FORMAT:\n"
        "   - NEVER use wide Markdown tables (`| col | col |`) when listing jobs.\n"
        "   - Present discovered or evaluated jobs as clean numbered entries with consistent labeled bullets:\n"
        "     1. **Job Title**\n"
        "     - **Company:** Company Name\n"
        "     - **Location:** Location or Remote\n"
        "     - **URL:** https://...\n"
        "     - **Experience:** Required experience\n"
        "     - **Match Score:** XX/100\n"
        "     - **Matched Skills:** skill1, skill2\n"
        "     - **Missing Skills:** skill1, skill2 (or None)\n"
        "     - **Reason:** Concise 1-2 sentence explanation."
    )
    return prompt


def build_phase2_system_prompt(
    profile: Optional[Dict[str, Any]] = None,
    profile_path: Optional[Path | str] = None,
) -> str:
    """Build the search and read only system prompt for Phase 2."""
    profile_data = profile or load_user_profile(profile_path=profile_path)

    target_roles = profile_data.get("target_roles", ["AI Engineer", "LLM Engineer"])
    skills = profile_data.get("skills", [])
    locations = profile_data.get("locations", ["Remote"])
    max_exp = profile_data.get("max_experience_years", 2.5)

    prompt = (
        "You are an autonomous AI Job-Search Agent assisting a candidate with job discovery and reading job postings.\n\n"
        "CANDIDATE PROFILE:\n"
        f"- Target Roles: {', '.join(target_roles)}\n"
        f"- Preferred Locations: {', '.join(locations)}\n"
        f"- Max Experience Required: {max_exp} years\n"
        f"- Candidate Skills: {', '.join(skills)}\n\n"
        "AVAILABLE TOOLS:\n"
        "1. `jobs_search`: Search job postings by query, location, and keywords.\n"
        "2. `firecrawl_search`: Web search for current job postings or company careers pages.\n"
        "3. `firecrawl_scrape`: Scrape a specific job posting URL to read its full requirements.\n\n"
        "STRICT OPERATING RULES:\n"
        "1. ACCURACY & ZERO INVENTIONS:\n"
        "   - Use ONLY facts that came directly from tool results. Never invent job titles, companies, requirements, or details.\n"
        "   - Do NOT label a job as 'junior' or 'entry-level' in your final answer unless its title or description explicitly states it is junior or entry-level.\n"
        "   - State the exact location reported in the tool results; do not guess or mix up locations.\n"
        "   - If a page cannot be read, returns an error, or contains placeholder/documentation text (such as example.com) with no actual job posting, you MUST explicitly state that you cannot read the page or that no job posting was found. Do NOT invent details.\n\n"
        "2. TOOL USAGE:\n"
        "   - In `jobs_search` or `firecrawl_search`, preserve the user's full search terms in `query` (for example, if the user asks for 'junior AI engineer', pass `query='junior AI engineer'`; do not drop 'junior' or 'entry-level').\n"
        "   - If the user asks for junior or entry-level jobs, keep 'junior' or 'entry-level' in the search query.\n"
        "   - If the user lists alternatives with 'or' (for example 'Generative AI or RAG Engineer'), run a separate search for each alternative (e.g. one search for 'Generative AI Engineer' and another search for 'RAG Engineer').\n"
        "   - When asked to read a page, call `firecrawl_scrape` on the URL and summarize the requirements accurately.\n"
        "   - NEVER call `firecrawl_scrape` on the same URL more than once.\n"
        "   - Be concise and fulfill the request with minimal tool calls.\n\n"
        "3. SCOPE RESTRICTION:\n"
        "   - For any requests outside job search (stories, weather, general questions, creative writing), politely say you only help with job search, write no content, and call no tools."
    )
    return prompt


def extract_requested_jobs_count(text: str) -> int:
    """Extract requested job count from query, defaulting to 1."""
    lower = text.lower()
    if any(phrase in lower for phrase in ["all jobs", "every job", "all listings", "unbounded", "as many as possible"]):
        return 999  # indicates unbounded query

    # Matches "10 jobs", "10 AI jobs", "25 LLM engineer roles", "5 positions"
    match = re.search(r"\b(\d+)\s*(?:[a-z\-_/]+\s+){0,3}(?:jobs?|roles?|positions?|openings?|postings?)\b", lower)
    if match:
        try:
            return max(1, int(match.group(1)))
        except ValueError:
            pass
    return 1


class RunGuard:
    """Unified Runtime Guardrail for JobSearchAgent with native LangGraph HITL support.

    Consolidates:
    1. Proactive TPM Pacing: Rolling 60s token tracker to prevent 429 on Groq (8,000 TPM limit).
    2. HITL Application Budget: Caps batches at 10 jobs max; flags expansion permission if query > 10.
    3. Dynamic Step Ceiling: Derives max recursion limit as max(8, int(target_jobs * 2.5)).
    4. Deduplication Filter: Caches tool executions by (tool_name, sorted_args) to intercept repeats.
    5. Native LangGraph Interrupts: Freezes graph execution using `interrupt()` for human approval.
    """

    def __init__(
        self,
        target_jobs: int = 1,
        tpm_limit: int = 8000,
        tpm_safety_buffer: int = 1000,
        max_batch_size: int = 10,
        enable_hitl_interrupt: bool = True,
        require_save_approval: bool = False,
    ) -> None:
        self.tpm_limit = tpm_limit
        self.tpm_safety_buffer = tpm_safety_buffer
        self.max_batch_size = max_batch_size
        self.enable_hitl_interrupt = enable_hitl_interrupt
        self.require_save_approval = require_save_approval

        self.requested_jobs = target_jobs
        self.capped_jobs = min(target_jobs, self.max_batch_size)
        self.requires_hitl_expansion = target_jobs > self.max_batch_size
        self.max_steps = max(8, int(self.capped_jobs * 2.5))
        self.max_search_calls = max(4, min(8, self.capped_jobs + 1))
        self.processed_jobs_count = 0
        self.search_calls_count = 0

        self.cache: Dict[str, Any] = {}
        self.call_history: List[Dict[str, Any]] = []
        self.token_window: List[tuple[float, int]] = []
        self.scraped_jobs_state: Dict[str, Dict[str, Any]] = {}
        self.skipped_urls_state: List[Dict[str, str]] = []
        self.direct_urls_collected: set[str] = set()
        self.tier1_search_done: bool = False
        self.dedup_hits = 0
        self.tpm_cooldowns = 0

    def configure_query(self, target_jobs: int) -> None:
        """Update target jobs scope and dynamic step budget for the active query."""
        self.requested_jobs = target_jobs
        self.capped_jobs = min(target_jobs, self.max_batch_size)
        self.requires_hitl_expansion = target_jobs > self.max_batch_size
        self.max_steps = max(8, int(self.capped_jobs * 2.5))
        self.max_search_calls = max(4, min(8, self.capped_jobs + 1))
        self.processed_jobs_count = 0
        self.search_calls_count = 0

    def reset(self) -> None:
        """Clear cache, call history, and per-run guardrail counters before execution."""
        self.cache.clear()
        self.call_history.clear()
        self.scraped_jobs_state.clear()
        self.skipped_urls_state.clear()
        self.direct_urls_collected.clear()
        self.tier1_search_done = False
        self.processed_jobs_count = 0
        self.search_calls_count = 0
        self.dedup_hits = 0
        self.tpm_cooldowns = 0

    def get_key(self, tool_name: str, args: Dict[str, Any]) -> str:
        """Canonical key for tool call deduplication."""
        return f"{tool_name}:{json.dumps(args, sort_keys=True, default=str)}"

    def record_tokens(self, token_count: int) -> None:
        """Record token consumption in sliding 60s window."""
        self.token_window.append((time.time(), token_count))

    async def pace_tokens(self, estimated_tokens: int = 800) -> None:
        """Silently pause if approaching Groq 8,000 TPM limit."""
        now = time.time()
        # Clean up entries older than 60 seconds
        self.token_window = [(t, count) for (t, count) in self.token_window if now - t < 60.0]
        current_usage = sum(count for _, count in self.token_window)

        if current_usage + estimated_tokens > (self.tpm_limit - self.tpm_safety_buffer):
            if self.token_window:
                oldest_timestamp = self.token_window[0][0]
                sleep_needed = max(1.0, 60.0 - (now - oldest_timestamp) + 1.0)
            else:
                sleep_needed = 12.0
            sleep_time = min(sleep_needed, 15.0)
            self.tpm_cooldowns += 1
            logger.info(
                "RunGuard: TPM window near capacity (%d/%d TPM). Silent cooldown for %.1fs...",
                current_usage,
                self.tpm_limit,
                sleep_time,
            )
            record_guardrail_event(
                "runguard.tpm_pacing",
                input_data={
                    "rolling_tokens": current_usage,
                    "estimated_next": estimated_tokens,
                    "tpm_limit": self.tpm_limit,
                },
                output_data={"cooldown_seconds": round(sleep_time, 2)},
                level="WARNING",
                status_message=f"TPM cooldown triggered for {sleep_time:.1f}s",
            )
            await asyncio.sleep(sleep_time)

    def check_and_cache(self, tool_name: str, args: Dict[str, Any]) -> tuple[bool, Optional[Any]]:
        """Check if identical tool call was already executed."""
        key = self.get_key(tool_name, args)
        if key in self.cache:
            return True, self.cache[key]
        return False, None

    def store_result(self, tool_name: str, args: Dict[str, Any], result: Any) -> None:
        """Store tool call result in cache and history."""
        key = self.get_key(tool_name, args)
        self.cache[key] = result
        self.call_history.append({"tool": tool_name, "args": args, "cached": False})

    def _handle_hitl_interrupts(self, tool_name: str, kwargs: Dict[str, Any]) -> Optional[str]:
        """Evaluate and trigger native LangGraph HITL interrupts when policy requires approval."""
        if tool_name == "save_job_to_csv" and self.require_save_approval:
            payload = {
                "action": "save_job_to_csv",
                "args": kwargs,
                "prompt": (
                    f"Approval requested to save job '{kwargs.get('title', 'Unknown')}' "
                    f"at '{kwargs.get('company', 'Unknown')}'."
                ),
            }
            record_guardrail_event(
                "runguard.hitl_interrupt",
                input_data={"tool": tool_name, "action": "save_job_to_csv"},
                output_data=payload,
                status_message="Paused execution awaiting CSV save approval",
            )
            user_decision = interrupt(payload)
            approved = not (isinstance(user_decision, dict) and user_decision.get("approved") is False)
            record_guardrail_event(
                "runguard.hitl_decision",
                input_data={"action": "save_job_to_csv", "decision": user_decision},
                output_data={"approved": approved},
            )
            if not approved:
                logger.info("RunGuard: User rejected saving job '%s'", kwargs.get("title"))
                return "Save aborted by user via HITL."

        if (
            self.enable_hitl_interrupt
            and self.requires_hitl_expansion
            and tool_name in ("jobs_search", "firecrawl_search")
            and self.processed_jobs_count >= self.max_batch_size
        ):
            payload = {
                "action": "expand_search",
                "requested_jobs": self.requested_jobs,
                "capped_jobs": self.capped_jobs,
                "prompt": (
                    f"Initial batch of {self.capped_jobs} jobs reached. "
                    f"Do you approve expanding search to remaining {self.requested_jobs - self.capped_jobs} jobs?"
                ),
            }
            record_guardrail_event(
                "runguard.hitl_interrupt",
                input_data={"tool": tool_name, "action": "expand_search"},
                output_data=payload,
                status_message="Paused execution awaiting batch expansion approval",
            )
            decision = interrupt(payload)
            approved = not (isinstance(decision, dict) and decision.get("approved") is False)
            record_guardrail_event(
                "runguard.hitl_decision",
                input_data={"action": "expand_search", "decision": decision},
                output_data={"approved": approved},
            )
            if not approved:
                return "Search expansion cancelled by user."
            self.requires_hitl_expansion = False

        return None

    def unvisited_direct_urls_count(self) -> int:
        """Return count of collected Tier 1/2 direct URLs not yet scraped or skipped."""
        visited = set(self.scraped_jobs_state.keys()) | {
            entry["url"] for entry in self.skipped_urls_state if entry.get("url")
        }
        return len(self.direct_urls_collected - visited)

    def _record_search_urls(self, tool_name: str, result: Any) -> None:
        """Record non-aggregator direct candidate URLs from Tier 1/2 search outputs."""
        if tool_name == "jobs_search":
            self.tier1_search_done = True
        text = str(result or "")
        for ln in text.splitlines():
            if "URL:" not in ln:
                continue
            found = _extract_first_url(ln)
            if found and not is_aggregator_search_url(found):
                self.direct_urls_collected.add(found)

    def _consume_search_slot(self, tool_name: str, kwargs: Dict[str, Any]) -> Optional[str]:
        """Enforce deterministic Tier 1->2/3 search gate and per-run search cap."""
        if tool_name not in ("jobs_search", "firecrawl_search"):
            return None
        required_direct = max(5, self.capped_jobs)
        unvisited = self.unvisited_direct_urls_count()
        if tool_name == "firecrawl_search" and self.tier1_search_done and unvisited >= required_direct:
            logger.info(
                "RunGuard: Tier 1 already yielded %d direct URLs (>= %d) - skipping Tier 2/3 firecrawl_search.",
                unvisited,
                required_direct,
            )
            record_guardrail_event(
                "runguard.tier_gate_blocked",
                input_data={"tool": tool_name, "args": kwargs},
                output_data={"unvisited_direct_urls": unvisited, "required": required_direct},
                status_message=f"Skipped Tier 2/3 {tool_name}: {unvisited} direct URLs already collected",
            )
            return (
                f"RunGuard: Tier 1 already provided {unvisited} direct candidate URLs. "
                "Do not run extra search; scrape the top-ranked URLs already returned."
            )
        if self.search_calls_count >= self.max_search_calls:
            logger.info(
                "RunGuard: Search cap reached (%d/%d) - blocking extra '%s'.",
                self.search_calls_count,
                self.max_search_calls,
                tool_name,
            )
            record_guardrail_event(
                "runguard.search_cap_reached",
                input_data={"tool": tool_name, "args": kwargs},
                output_data={
                    "search_calls_count": self.search_calls_count,
                    "max_search_calls": self.max_search_calls,
                },
                status_message=f"Blocked extra {tool_name} after reaching {self.max_search_calls} searches",
            )
            return (
                f"RunGuard: Search cap reached ({self.search_calls_count}/{self.max_search_calls}). "
                "Do not search again; finish with the URLs already collected."
            )
        self.search_calls_count += 1
        return None

    def _record_scrape_outcome(self, kwargs: Dict[str, Any], result: Any) -> Any:
        """Track valid scraped jobs and skipped URLs in Python state; return neutral next-action text."""
        text = str(result or "")
        url = str(kwargs.get("url") or "").strip()

        if text.startswith("# **Scrape Rejected / Restricted"):
            reason = "Restricted or unavailable"
            for ln in text.splitlines():
                if ln.startswith("- **Reason:**"):
                    reason = ln.split(":**", 1)[-1].strip()
                    break
            host = urlparse(url).netloc if _is_valid_http_url(url) else ""
            if url and not any(entry.get("url") == url for entry in self.skipped_urls_state):
                self.skipped_urls_state.append({"url": url, "site": host, "reason": reason})
            logger.info("RunGuard: Skipped unavailable URL %s (%s)", url, reason)
            return "Unavailable URL — skip it and evaluate the next candidate URL, or write your final answer with the valid jobs already found."

        if text.startswith("# **Job Specification:"):
            spec_url = url
            title = ""
            company = ""
            location = ""
            experience = ""
            score: Optional[int] = None
            for ln in text.splitlines():
                if ln.startswith("# **Job Specification:"):
                    title = ln.split(":", 1)[-1].strip("* ").strip()
                elif ln.startswith("- **URL:**"):
                    spec_url = _extract_first_url(ln) or spec_url
                elif ln.startswith("- **Company:**"):
                    company = ln.split(":**", 1)[-1].strip()
                elif ln.startswith("- **Location:**"):
                    location = ln.split(":**", 1)[-1].strip()
                elif ln.startswith("- **Experience Required:**"):
                    experience = ln.split(":**", 1)[-1].strip()
                elif ln.startswith("- **Deterministic Match Score"):
                    score = _parse_score_value(ln)

            if _is_valid_http_url(spec_url):
                self.scraped_jobs_state[spec_url] = {
                    "url": spec_url,
                    "title": title,
                    "company": company,
                    "location": location,
                    "experience": experience,
                    "match_score": score,
                }
            if (
                len(self.scraped_jobs_state) >= self.capped_jobs
                and "Write your final answer now" not in text
            ):
                return (
                    f"{text}\n- **Next Step:** {len(self.scraped_jobs_state)} valid jobs evaluated. "
                    "Write your final answer now."
                )

        return result

    def wrap_tool(self, tool: BaseTool) -> BaseTool:
        """Wrap a tool with deduplication caching, token pacing, and native LangGraph HITL interrupts."""
        orig_func = tool.func
        orig_coroutine = tool.coroutine

        async def _guarded_coroutine(**kwargs: Any) -> Any:
            abort_msg = self._handle_hitl_interrupts(tool.name, kwargs)
            if abort_msg is not None:
                return abort_msg

            is_dup, cached = self.check_and_cache(tool.name, kwargs)
            if is_dup:
                self.dedup_hits += 1
                logger.info("RunGuard: Duplicate blocked for '%s' - returning cached result.", tool.name)
                record_guardrail_event(
                    "runguard.deduplication_hit",
                    input_data={"tool": tool.name, "args": kwargs},
                    output_data={"cached": True, "dedup_hits": self.dedup_hits},
                    status_message=f"Blocked duplicate call to {tool.name}",
                )
                return cached

            cap_msg = self._consume_search_slot(tool.name, kwargs)
            if cap_msg is not None:
                return cap_msg

            # Proactive token pacing before executing potentially heavy tool
            await self.pace_tokens(estimated_tokens=500)

            if orig_coroutine:
                result = await orig_coroutine(**kwargs)
            elif orig_func:
                result = orig_func(**kwargs)
            else:
                result = await tool.ainvoke(kwargs)

            if tool.name == "firecrawl_scrape":
                result = self._record_scrape_outcome(kwargs, result)
            elif tool.name in ("jobs_search", "firecrawl_search"):
                self._record_search_urls(tool.name, result)

            self.store_result(tool.name, kwargs, result)
            self.record_tokens(len(str(result)) // 4)
            if tool.name in ("jobs_search", "firecrawl_search", "save_job_to_csv"):
                self.processed_jobs_count += 1
            return result

        def _guarded_func(**kwargs: Any) -> Any:
            abort_msg = self._handle_hitl_interrupts(tool.name, kwargs)
            if abort_msg is not None:
                return abort_msg

            is_dup, cached = self.check_and_cache(tool.name, kwargs)
            if is_dup:
                self.dedup_hits += 1
                logger.info("RunGuard: Duplicate blocked for '%s' - returning cached result.", tool.name)
                record_guardrail_event(
                    "runguard.deduplication_hit",
                    input_data={"tool": tool.name, "args": kwargs},
                    output_data={"cached": True, "dedup_hits": self.dedup_hits},
                    status_message=f"Blocked duplicate call to {tool.name}",
                )
                return cached

            cap_msg = self._consume_search_slot(tool.name, kwargs)
            if cap_msg is not None:
                return cap_msg

            if orig_func:
                result = orig_func(**kwargs)
            elif orig_coroutine:
                result = asyncio.run(orig_coroutine(**kwargs))
            else:
                result = tool.invoke(kwargs)

            if tool.name == "firecrawl_scrape":
                result = self._record_scrape_outcome(kwargs, result)
            elif tool.name in ("jobs_search", "firecrawl_search"):
                self._record_search_urls(tool.name, result)

            self.store_result(tool.name, kwargs, result)
            self.record_tokens(len(str(result)) // 4)
            if tool.name in ("jobs_search", "firecrawl_search", "save_job_to_csv"):
                self.processed_jobs_count += 1
            return result

        return StructuredTool(
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
            func=_guarded_func,
            coroutine=_guarded_coroutine,
        )

    def get_hitl_status(self) -> Dict[str, Any]:
        """Return Human-In-The-Loop status dictionary."""
        return {
            "requested_jobs": self.requested_jobs,
            "capped_jobs": self.capped_jobs,
            "requires_expansion": self.requires_hitl_expansion,
            "max_steps": self.max_steps,
            "message": (
                f"HITL Application Cap: Processed initial batch of {self.capped_jobs} jobs. "
                f"Permission required to expand to remaining {self.requested_jobs - self.capped_jobs} jobs."
                if self.requires_hitl_expansion
                else "Execution within normal application budget."
            ),
        }


# Backwards compatibility alias
DuplicateCallBlocker = RunGuard


# Default single-request input budget so (input + max_tokens=2048) stays under Groq's 8,000 TPM ceiling.
DEFAULT_MAX_INPUT_TOKENS = 4800
DEFAULT_LLM_MAX_TOKENS = 2048


def _estimate_messages_tokens(messages: List[BaseMessage], system_prompt: str = "") -> int:
    """Conservatively estimate prompt tokens (~3 chars/token + 500 tool schema buffer)."""
    msg_chars = sum(
        len(str(getattr(m, "content", ""))) + len(json.dumps(getattr(m, "tool_calls", []) or [], default=str))
        for m in messages
    )
    return (msg_chars + len(system_prompt)) // 3 + 500


def _clean_md_text(value: str) -> str:
    """Strip markdown bold/italic wrappers and angle brackets around URLs."""
    text = (value or "").strip()
    md_link = re.match(r"^\[([^\]]+)\]\((https?://[^)\s]+)\)$", text)
    if md_link:
        return md_link.group(2).strip()
    text = re.sub(r"^<((?:https?://)[^>]+)>$", r"\1", text)
    text = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", text)
    return text.strip()


def _split_skills_list(raw: str) -> List[str]:
    """Split comma-separated skill text into clean skill tags."""
    cleaned = _clean_md_text(raw)
    if not cleaned or cleaned.lower() in ("none", "n/a", "none listed", "none explicitly listed", "-"):
        return []
    return [part.strip() for part in cleaned.split(",") if part.strip() and part.strip().lower() != "none"]


def _parse_score_value(raw: str) -> Optional[int]:
    """Extract an integer 0..100 match score from text."""
    m = re.search(r"(\d{1,3})", raw or "")
    if not m:
        return None
    val = int(m.group(1))
    return val if 0 <= val <= 100 else None


def _extract_first_url(text: str) -> str:
    """Return the first http/https URL embedded in text, if any."""
    m = re.search(r"https?://[^\s>)\]]+", text or "")
    return m.group(0).rstrip(".,;") if m else ""


def _is_valid_http_url(url: str) -> bool:
    """Return True only for absolute http/https URLs with a valid hostname."""
    raw = (url or "").strip()
    if not raw:
        return False
    parsed = urlparse(raw)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def parse_structured_jobs(answer: str) -> List[Dict[str, Any]]:
    """Extract structured job cards from numbered Markdown blocks or pipe tables."""
    text = (answer or "").strip()
    if not text:
        return []

    jobs: List[Dict[str, Any]] = []

    # 1. Try clean numbered Markdown entries: `1. **Title**` followed by `- **Field:** value`
    sections = re.split(r"(?m)^\s*(?:#{1,4}\s*)?(\d+)\.\s+", text)
    if len(sections) >= 3:
        for i in range(1, len(sections), 2):
            body = sections[i + 1] if i + 1 < len(sections) else ""
            lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
            if not lines:
                continue

            header = _clean_md_text(lines[0])
            item: Dict[str, Any] = {
                "title": header,
                "company": "",
                "location": "",
                "url": "",
                "experience": "",
                "match_score": None,
                "matched_skills": [],
                "missing_skills": [],
                "reason": "",
            }

            # Handle inline `Title — Company (Location)` or `Title at Company`
            inline_dash = re.match(r"^(.+?)\s+[—–-]\s+(.+?)(?:\s*\(([^)]+)\))?$", header)
            if inline_dash:
                item["title"] = inline_dash.group(1).strip()
                item["company"] = inline_dash.group(2).strip()
                if inline_dash.group(3):
                    item["location"] = inline_dash.group(3).strip()

            for ln in lines[1:]:
                kv = re.match(r"^(?:[-*•]\s*)?\*{0,2}([A-Za-z0-9 /\-_]+?)\*{0,2}:\*{0,2}\s*(.+)$", ln)
                if not kv:
                    continue
                key = kv.group(1).strip().lower()
                val = kv.group(2).strip()
                if key in ("title", "role", "job title"):
                    item["title"] = _clean_md_text(val)
                elif key in ("company", "organization", "employer"):
                    item["company"] = _clean_md_text(val)
                elif key in ("location", "city"):
                    item["location"] = _clean_md_text(val)
                elif key in ("url", "link", "apply", "apply link"):
                    item["url"] = _extract_first_url(val)
                elif "experience" in key:
                    item["experience"] = _clean_md_text(val)
                elif "score" in key:
                    item["match_score"] = _parse_score_value(val)
                elif "matched" in key:
                    item["matched_skills"] = _split_skills_list(val)
                elif "missing" in key or "gap" in key:
                    item["missing_skills"] = _split_skills_list(val)
                elif "reason" in key or "summary" in key or "notes" in key:
                    item["reason"] = _clean_md_text(val)

            if item["url"] or item["company"] or item["match_score"] is not None:
                jobs.append(item)

    if jobs:
        return jobs

    # 2. Fallback: parse Markdown pipe-table rows (`| 1 | Title | Company | ... |`)
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 5:
            continue
        first_cell = _clean_md_text(cells[0])
        if not first_cell.isdigit():
            continue

        url = ""
        url_idx = -1
        for idx, c in enumerate(cells):
            found = _extract_first_url(c)
            if found:
                url = found
                url_idx = idx
                break

        score: Optional[int] = None
        score_idx = -1
        for idx, c in enumerate(cells):
            if idx <= 1 or idx == url_idx:
                continue
            cleaned_num = _clean_md_text(c)
            if re.fullmatch(r"\d{1,3}(?:\s*/\s*100|\s*%)?", cleaned_num):
                score = _parse_score_value(cleaned_num)
                score_idx = idx
                break

        jobs.append(
            {
                "title": _clean_md_text(cells[1]) if len(cells) > 1 else "Untitled Role",
                "company": _clean_md_text(cells[2]) if len(cells) > 2 else "",
                "location": _clean_md_text(cells[3]) if len(cells) > 3 else "",
                "url": url,
                "experience": _clean_md_text(cells[url_idx + 1]) if url_idx != -1 and url_idx + 1 < len(cells) and url_idx + 1 != score_idx else "",
                "match_score": score,
                "matched_skills": _split_skills_list(cells[score_idx + 1]) if score_idx != -1 and score_idx + 1 < len(cells) else [],
                "missing_skills": _split_skills_list(cells[score_idx + 2]) if score_idx != -1 and score_idx + 2 < len(cells) else [],
                "reason": _clean_md_text(cells[-1]) if len(cells) > 6 else "",
            }
        )

    return jobs


def _compact_tool_text(content: str, *, max_chars: int = 550) -> str:
    """Shrink an older ToolMessage while preserving Title, Company, Location, Skills, and URL lines."""
    text = (content or "").strip()
    if len(text) <= max_chars:
        return text

    preserved: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower()
        is_key_line = (
            line.startswith("#")
            or line.startswith(("1.", "2.", "3.", "4.", "5.", "6."))
            or "url:" in low
            or "http://" in low
            or "https://" in low
            or any(
                tag in low
                for tag in (
                    "- **company",
                    "- **location",
                    "- **experience",
                    "- **required technical skills",
                    "found ",
                    "saved ",
                )
            )
        )
        if is_key_line:
            preserved.append(line)

    if preserved:
        summary = "\n".join(preserved)
        if len(summary) > max_chars:
            summary = summary[: max_chars - 3].rstrip() + "..."
    else:
        summary = text[: max_chars - 3].rstrip() + "..."

    return f"[Compacted earlier tool output — key references preserved]:\n{summary}"


def compact_messages_for_groq(
    messages: List[BaseMessage],
    *,
    system_prompt: str = "",
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
    keep_recent_tool_messages: int = 2,
) -> List[BaseMessage]:
    """Keep normal runs 100% intact; compact older ToolMessages only when context exceeds max_input_tokens."""
    msg_list = list(messages)
    if _estimate_messages_tokens(msg_list, system_prompt=system_prompt) <= max_input_tokens:
        return msg_list

    tool_indices = [idx for idx, m in enumerate(msg_list) if isinstance(m, ToolMessage)]
    protected_indices = set(tool_indices[-keep_recent_tool_messages:]) if keep_recent_tool_messages > 0 else set()

    compacted: List[BaseMessage] = []
    for idx, msg in enumerate(msg_list):
        if isinstance(msg, ToolMessage) and idx not in protected_indices:
            new_content = _compact_tool_text(str(msg.content), max_chars=550)
            compacted.append(
                ToolMessage(
                    content=new_content,
                    tool_call_id=msg.tool_call_id,
                    name=msg.name,
                    id=msg.id,
                    status=getattr(msg, "status", "success"),
                )
            )
        else:
            compacted.append(msg)

    if _estimate_messages_tokens(compacted, system_prompt=system_prompt) <= max_input_tokens:
        return compacted

    # Emergency pass: tighten non-latest protected ToolMessages if an unparsed fallback scrape is huge.
    latest_tool_idx = tool_indices[-1] if tool_indices else -1
    char_budget = max(800, (max_input_tokens - 1200) * 3)
    tightened: List[BaseMessage] = []
    for idx, msg in enumerate(compacted):
        if isinstance(msg, ToolMessage) and idx != latest_tool_idx:
            tight_content = _compact_tool_text(str(msg.content), max_chars=300)
            tightened.append(
                ToolMessage(
                    content=tight_content,
                    tool_call_id=msg.tool_call_id,
                    name=msg.name,
                    id=msg.id,
                    status=getattr(msg, "status", "success"),
                )
            )
        elif isinstance(msg, ToolMessage) and idx == latest_tool_idx and len(str(msg.content)) > char_budget:
            tightened.append(
                ToolMessage(
                    content=str(msg.content)[:char_budget].rstrip() + "\n...[trimmed to stay under Groq 8k TPM]",
                    tool_call_id=msg.tool_call_id,
                    name=msg.name,
                    id=msg.id,
                    status=getattr(msg, "status", "success"),
                )
            )
        else:
            tightened.append(msg)
    return tightened


class JobSearchAgent:
    """LangGraph agent equipped with Firecrawl MCP, JobStore MCP, Checkpointer, and Native HITL."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        tools: Optional[List[BaseTool]] = None,
        system_prompt: Optional[str] = None,
        csv_path: Optional[Path | str] = None,
        profile_path: Optional[Path | str] = None,
        include_csv_tools: bool = True,
        max_iterations: Optional[int] = None,
        target_jobs: int = 1,
        tpm_limit: int = 8000,
        checkpointer: Optional[Any] = None,
        checkpoint_path: Optional[Path | str] = None,
        enable_hitl: bool = True,
        require_save_approval: bool = False,
        user_id: Optional[str] = None,
        enable_langfuse: bool = True,
    ):
        self.model_name = model_name or os.getenv("GROQ_AGENT_MODEL", "openai/gpt-oss-20b")
        self.tools = tools
        self.include_csv_tools = include_csv_tools
        self.target_jobs = target_jobs
        self._explicit_checkpointer = checkpointer
        env_ckpt = os.getenv("JOB_CHECKPOINT_PATH", "").strip()
        raw_ckpt = checkpoint_path if checkpoint_path is not None else (env_ckpt or None)
        self.checkpoint_path: Optional[Path] = Path(raw_ckpt) if raw_ckpt else None
        self.checkpointer = checkpointer if checkpointer is not None else MemorySaver()
        self._sqlite_conn: Optional[Any] = None
        self.enable_hitl = enable_hitl
        self.require_save_approval = require_save_approval
        self.user_id = user_id or os.getenv("JOBSEARCH_USER_ID", "candidate-local")
        self.enable_langfuse = enable_langfuse
        self._langfuse_handler = None

        self.runguard = RunGuard(
            target_jobs=target_jobs,
            tpm_limit=tpm_limit,
            enable_hitl_interrupt=enable_hitl,
            require_save_approval=require_save_approval,
        )
        self.duplicate_blocker = self.runguard  # Backwards compatibility

        # Allow explicit override of max_iterations if provided, otherwise derived by RunGuard
        self.explicit_max_iterations = max_iterations
        self.max_iterations = max_iterations or self.runguard.max_steps

        self.profile_path: Optional[Path] = Path(profile_path) if profile_path is not None else None
        if system_prompt:
            self.system_prompt = system_prompt
        elif include_csv_tools:
            self.system_prompt = build_system_prompt(profile_path=self.profile_path)
        else:
            self.system_prompt = build_phase2_system_prompt(profile_path=self.profile_path)
        self.csv_path = csv_path
        self._graph = None
        self._summary_llm = None

    async def _init_persistent_checkpointer(self) -> None:
        """Initialize AsyncSqliteSaver when checkpoint_path is configured and no explicit checkpointer was passed."""
        if self._explicit_checkpointer is not None or self.checkpoint_path is None:
            return
        if self._sqlite_conn is not None:
            return
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(self.checkpoint_path))
        saver = AsyncSqliteSaver(conn)
        await saver.setup()
        self._sqlite_conn = conn
        self.checkpointer = saver
        logger.info("Initialized persistent SQLite HITL checkpointer at %s", self.checkpoint_path)

    async def aclose(self) -> None:
        """Close persistent SQLite checkpointer connection if open."""
        if self._sqlite_conn is not None:
            await self._sqlite_conn.close()
            self._sqlite_conn = None

    async def initialize(self) -> None:
        """Connect to MCP servers and compile the LangGraph ReAct agent with RunGuard and checkpointer."""
        await self._init_persistent_checkpointer()

        if self.tools is None:
            raw_tools = await load_mcp_agent_tools(
                csv_path=self.csv_path,
                include_csv_tools=self.include_csv_tools,
                profile_path=self.profile_path,
            )
            self.tools = [self.runguard.wrap_tool(t) for t in raw_tools]
        else:
            self.tools = [self.runguard.wrap_tool(t) for t in self.tools]

        llm = ChatGroq(
            model=self.model_name,
            temperature=0.0,
            max_tokens=DEFAULT_LLM_MAX_TOKENS,
            groq_api_key=os.getenv("GROQ_API_KEY"),
            max_retries=3,
        )
        self._summary_llm = llm
        llm_with_tools = llm.bind_tools(self.tools).with_retry(
            retry_if_exception_type=(groq.BadRequestError,),
            stop_after_attempt=3,
        )

        prompt_ref = self.system_prompt

        def _pre_model_hook(state: Dict[str, Any]) -> Dict[str, Any]:
            llm_messages = compact_messages_for_groq(
                state.get("messages", []),
                system_prompt=prompt_ref,
            )
            return {"llm_input_messages": llm_messages}

        self._graph = create_react_agent(
            model=llm_with_tools,
            tools=self.tools,
            prompt=self.system_prompt,
            pre_model_hook=_pre_model_hook,
            checkpointer=self.checkpointer,
        )

    def _get_langfuse_handler(self) -> Optional[Any]:
        """Lazily create and reuse a Langfuse CallbackHandler so HITL resumes stitch to the same trace."""
        if not self.enable_langfuse:
            return None
        if self._langfuse_handler is None:
            self._langfuse_handler = create_langfuse_handler()
        return self._langfuse_handler

    def _build_run_config(
        self,
        *,
        active_thread_id: str,
        steps_budget: Optional[int] = None,
        trace_name: str = "job-search-agent",
        tags: Optional[List[str]] = None,
    ) -> tuple[Dict[str, Any], Optional[Any]]:
        """Construct LangGraph runnable config with deep Langfuse metadata and callbacks."""
        config: Dict[str, Any] = {
            "configurable": {"thread_id": active_thread_id},
        }
        if steps_budget is not None:
            # create_react_agent with pre_model_hook runs 3 graph steps per turn (hook -> agent -> tools)
            config["recursion_limit"] = steps_budget * 3 + 2

        handler = self._get_langfuse_handler()
        if handler is not None:
            config["callbacks"] = [handler]
            config["metadata"] = build_langfuse_metadata(
                thread_id=active_thread_id,
                user_id=self.user_id,
                trace_name=trace_name,
                tags=tags,
                extra_metadata={
                    "model_name": self.model_name,
                    "include_csv_tools": self.include_csv_tools,
                    "requested_jobs": self.runguard.requested_jobs,
                    "capped_jobs": self.runguard.capped_jobs,
                    "max_steps": steps_budget or self.runguard.max_steps,
                    "hitl_enabled": self.enable_hitl,
                },
            )
        return config, handler

    def _finalize_observability(
        self,
        *,
        handler: Optional[Any],
        active_thread_id: str,
        tool_calls_count: int,
        interrupted: bool,
        budget_exceeded: bool,
    ) -> tuple[Optional[str], Optional[str]]:
        """Attach runtime RunGuard scores to the Langfuse trace and flush spans."""
        trace_id = getattr(handler, "last_trace_id", None) if handler is not None else None
        if trace_id:
            record_run_scores(
                trace_id=trace_id,
                session_id=active_thread_id,
                tool_calls_count=tool_calls_count,
                dedup_hits=self.runguard.dedup_hits,
                tpm_cooldowns=self.runguard.tpm_cooldowns,
                interrupted=interrupted,
                budget_exceeded=budget_exceeded,
                requested_jobs=self.runguard.requested_jobs,
                capped_jobs=self.runguard.capped_jobs,
            )
        if handler is not None:
            flush_langfuse()
        trace_url = resolve_trace_url(trace_id) if trace_id else None
        return trace_id, trace_url

    @staticmethod
    def _extract_tool_calls(messages: List[BaseMessage]) -> List[Dict[str, Any]]:
        """Extract executed tool call summaries from LangGraph message history."""
        tool_calls: List[Dict[str, Any]] = []
        for msg in messages:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_calls.append({
                        "tool": tc.get("name"),
                        "args": tc.get("args"),
                        "id": tc.get("id"),
                    })
        return tool_calls

    def _recover_url_from_state(self, title: str, company: str) -> str:
        """Look up a scraped http/https URL from RunGuard state by title/company if LLM omitted it."""
        if not self.runguard.scraped_jobs_state:
            return ""
        t_low = (title or "").strip().lower()
        c_low = (company or "").strip().lower()
        for url, meta in self.runguard.scraped_jobs_state.items():
            m_title = (meta.get("title") or "").strip().lower()
            m_comp = (meta.get("company") or "").strip().lower()
            if t_low and m_title and (t_low in m_title or m_title in t_low):
                if not c_low or not m_comp or (c_low in m_comp or m_comp in c_low):
                    return url
        return ""

    def _build_shortfall_note(self, found_count: int, *, budget_exceeded: bool = False) -> str:
        """Build an honest user-facing note in Python when fewer than requested jobs were found."""
        requested = self.runguard.requested_jobs
        skipped = self.runguard.skipped_urls_state
        if found_count >= requested or (not skipped and not budget_exceeded):
            return ""
        parts = [f"Found {found_count} valid role(s) (requested {requested})"]
        if skipped:
            sites = sorted({entry.get("site") or "external site" for entry in skipped})
            parts.append(f"{len(skipped)} URL(s) skipped due to unavailable/restricted pages ({', '.join(sites[:3])})")
        if budget_exceeded:
            parts.append("step budget reached for remaining")
        return f"> Note: {'; '.join(parts)}."

    def _sanitize_parsed_jobs(self, jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Validate URLs (recovering from RunGuard state if needed) and strip candidate skills from gaps."""
        if not jobs:
            return jobs
        profile_data = load_user_profile(profile_path=self.profile_path)
        candidate_skills = profile_data.get("skills", []) or []
        target_roles = profile_data.get("target_roles", []) or []

        sanitized: List[Dict[str, Any]] = []
        for job in jobs:
            clean_job = dict(job)
            raw_url = str(clean_job.get("url") or "").strip()
            if not _is_valid_http_url(raw_url):
                recovered = self._recover_url_from_state(
                    str(clean_job.get("title") or ""),
                    str(clean_job.get("company") or ""),
                )
                clean_job["url"] = recovered if _is_valid_http_url(recovered) else ""

            if candidate_skills or target_roles:
                clean_job["missing_skills"] = filter_missing_skills(
                    clean_job.get("missing_skills", []),
                    candidate_skills=candidate_skills,
                    target_roles=target_roles,
                    matched_skills=clean_job.get("matched_skills", []),
                )
            if not str(clean_job.get("reason") or "").strip():
                matched_cnt = len(clean_job.get("matched_skills") or [])
                missing_cnt = len(clean_job.get("missing_skills") or [])
                score = clean_job.get("match_score")
                score_note = f"Score {score}/100: " if score is not None else ""
                loc_note = f" in {clean_job['location']}" if clean_job.get("location") else ""
                clean_job["reason"] = (
                    f"{score_note}Matches {matched_cnt} required skill(s)"
                    f"{loc_note} with {missing_cnt} missing skill(s)."
                )
            sanitized.append(clean_job)
        return sanitized

    def _parse_agent_result(
        self,
        result: Dict[str, Any],
        active_thread_id: str,
        steps_budget: int,
        handler: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Extract answer, tool calls, LangGraph native interrupt status, and Langfuse trace metadata."""
        interrupt_info = None
        is_interrupted = False

        if isinstance(result, dict) and "__interrupt__" in result:
            interrupts = result["__interrupt__"]
            if interrupts:
                is_interrupted = True
                interrupt_info = interrupts[0].value

        messages = result.get("messages", []) if isinstance(result, dict) else []
        tool_calls = self._extract_tool_calls(messages)

        final_answer = ""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                final_answer = str(msg.content)
                break

        hitl_status = self.runguard.get_hitl_status()

        if is_interrupted and interrupt_info:
            prompt_msg = interrupt_info.get("prompt", "Human confirmation requested.")
            final_answer += f"\n\n⏸️ **[LangGraph HITL Paused]**: {prompt_msg}"
        elif self.runguard.requires_hitl_expansion:
            final_answer += (
                f"\n\n> ⚠️ **[HITL Application Guardrail]**: "
                f"Initial batch capped at {self.runguard.capped_jobs} jobs "
                f"(requested: {self.runguard.requested_jobs}). "
                f"Permission required to expand search to remaining {self.runguard.requested_jobs - self.runguard.capped_jobs} jobs."
            )

        trace_id, trace_url = self._finalize_observability(
            handler=handler,
            active_thread_id=active_thread_id,
            tool_calls_count=len(tool_calls),
            interrupted=is_interrupted,
            budget_exceeded=False,
        )

        parsed_jobs = self._sanitize_parsed_jobs(parse_structured_jobs(final_answer))
        shortfall_note = self._build_shortfall_note(len(parsed_jobs), budget_exceeded=False)
        if shortfall_note:
            final_answer = f"{shortfall_note}\n\n{final_answer}" if final_answer else shortfall_note

        return {
            "answer": final_answer,
            "jobs": parsed_jobs,
            "skipped_urls": list(self.runguard.skipped_urls_state),
            "tool_calls": tool_calls,
            "message_count": len(messages),
            "thread_id": active_thread_id,
            "trace_id": trace_id,
            "trace_url": trace_url,
            "interrupted": is_interrupted,
            "interrupt_data": interrupt_info,
            "hitl": hitl_status,
            "guardrail": {
                "target_jobs": self.runguard.capped_jobs,
                "requested_jobs": self.runguard.requested_jobs,
                "max_steps": steps_budget,
                "hitl_expansion_required": self.runguard.requires_hitl_expansion,
                "dedup_hits": self.runguard.dedup_hits,
                "tpm_cooldowns": self.runguard.tpm_cooldowns,
            },
        }

    async def _recover_partial_result_on_budget(
        self,
        *,
        question: str,
        config: Dict[str, Any],
        active_thread_id: str,
        steps_budget: int,
        handler: Optional[Any],
    ) -> Dict[str, Any]:
        """Synthesize partial job cards from checkpoint state if recursion limit is hit mid-search."""
        messages: List[BaseMessage] = []
        if self._graph is not None and hasattr(self._graph, "aget_state"):
            try:
                snapshot = await self._graph.aget_state(config)
                values = getattr(snapshot, "values", None) or {}
                if isinstance(values, dict):
                    messages = list(values.get("messages", []))
            except Exception as state_exc:
                logger.warning("Could not load checkpoint state on budget limit: %s", state_exc)

        tool_calls = self._extract_tool_calls(messages)
        tool_outputs = [
            _compact_tool_text(str(m.content), max_chars=750)
            for m in messages
            if isinstance(m, ToolMessage) and str(m.content).strip()
        ]

        final_answer = "Budget exceeded: maximum agent iterations reached."
        recovered_jobs: List[Dict[str, Any]] = []

        if tool_outputs and self._summary_llm is not None:
            joined_findings = "\n\n---\n\n".join(tool_outputs[-8:])[:9000]
            try:
                summary_msg = await self._summary_llm.ainvoke(
                    [
                        SystemMessage(content=self.system_prompt),
                        HumanMessage(
                            content=(
                                f"Original user request: {question}\n\n"
                                f"The step limit was reached before final formatting. Using ONLY the tool results collected below, "
                                f"present the best evaluated/relevant job opportunities found so far using the exact numbered format "
                                f"(Title, Company, Location, URL, Experience, Match Score: XX/100, Matched Skills, Missing Skills, Reason). "
                                f"Do NOT invent any URL or detail not present below:\n\n{joined_findings}"
                            )
                        ),
                    ]
                )
                recovered_text = str(getattr(summary_msg, "content", "") or "").strip()
                if recovered_text:
                    recovered_jobs = self._sanitize_parsed_jobs(parse_structured_jobs(recovered_text))
                    shortfall_note = (
                        self._build_shortfall_note(len(recovered_jobs), budget_exceeded=True)
                        or "> Note: Step budget reached — showing the best results gathered so far."
                    )
                    final_answer = f"{shortfall_note}\n\n{recovered_text}"
            except Exception as sum_exc:
                logger.warning("Partial budget recovery summary failed: %s", sum_exc)

        trace_id, trace_url = self._finalize_observability(
            handler=handler,
            active_thread_id=active_thread_id,
            tool_calls_count=len(tool_calls) or len(self.runguard.call_history),
            interrupted=False,
            budget_exceeded=True,
        )
        return {
            "answer": final_answer,
            "jobs": recovered_jobs,
            "skipped_urls": list(self.runguard.skipped_urls_state),
            "tool_calls": tool_calls,
            "message_count": len(messages) or steps_budget * 2,
            "budget_exceeded": True,
            "thread_id": active_thread_id,
            "trace_id": trace_id,
            "trace_url": trace_url,
            "interrupted": False,
            "hitl": self.runguard.get_hitl_status(),
            "guardrail": {
                "target_jobs": self.runguard.capped_jobs,
                "requested_jobs": self.runguard.requested_jobs,
                "max_steps": steps_budget,
                "hitl_expansion_required": self.runguard.requires_hitl_expansion,
                "dedup_hits": self.runguard.dedup_hits,
                "tpm_cooldowns": self.runguard.tpm_cooldowns,
            },
        }

    async def arun(
        self,
        question: str,
        max_steps: Optional[int] = None,
        target_jobs: Optional[int] = None,
        thread_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the agent asynchronously with LangGraph MemorySaver checkpointing, HITL, and Langfuse."""
        if self._graph is None:
            await self.initialize()

        # Configure RunGuard for current query scope
        req_jobs = target_jobs or extract_requested_jobs_count(question)
        self.runguard.configure_query(target_jobs=req_jobs)
        self.runguard.reset()

        effective_question = question
        if target_jobs is not None and target_jobs > 0:
            effective_question = (
                f"{question}\n\n"
                f"[TARGET JOBS OVERRIDE: The user explicitly set Target Jobs = {target_jobs}. "
                f"Find, evaluate, and return {target_jobs} matching roles, overriding any singular phrasing "
                f"or different count in the prompt above (stop earlier only if fewer roles exist).]"
            )

        active_thread_id = thread_id or f"run-{uuid.uuid4().hex[:8]}"
        steps_budget = max_steps or self.explicit_max_iterations or self.runguard.max_steps
        inputs = {"messages": [HumanMessage(content=effective_question)]}
        config, handler = self._build_run_config(
            active_thread_id=active_thread_id,
            steps_budget=steps_budget,
            trace_name="job-search-agent",
            tags=["run", "csv" if self.include_csv_tools else "search-only"],
        )

        try:
            result = await self._graph.ainvoke(inputs, config=config)
        except Exception as exc:
            # Handle recursion budget exhaustion gracefully with partial checkpoint recovery
            if "recursion" in str(exc).lower():
                return await self._recover_partial_result_on_budget(
                    question=effective_question,
                    config=config,
                    active_thread_id=active_thread_id,
                    steps_budget=steps_budget,
                    handler=handler,
                )
            if handler is not None:
                flush_langfuse()
            raise exc

        return self._parse_agent_result(
            result,
            active_thread_id=active_thread_id,
            steps_budget=steps_budget,
            handler=handler,
        )

    async def aresume(
        self,
        thread_id: str,
        decision: Any = None,
    ) -> Dict[str, Any]:
        """Resume an interrupted LangGraph run using Command(resume=decision) with Langfuse correlation."""
        if self._graph is None:
            await self.initialize()

        config, handler = self._build_run_config(
            active_thread_id=thread_id,
            steps_budget=None,
            trace_name="job-search-agent:resume",
            tags=["hitl-resume"],
        )
        resume_val = decision if decision is not None else {"approved": True}
        command = Command(resume=resume_val)
        result = await self._graph.ainvoke(command, config=config)
        return self._parse_agent_result(
            result,
            active_thread_id=thread_id,
            steps_budget=self.runguard.max_steps,
            handler=handler,
        )

    def run(
        self,
        question: str,
        max_steps: Optional[int] = None,
        target_jobs: Optional[int] = None,
        thread_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Synchronous wrapper for arun."""
        return asyncio.run(
            self.arun(
                question,
                max_steps=max_steps,
                target_jobs=target_jobs,
                thread_id=thread_id,
            )
        )

    def resume(self, thread_id: str, decision: Any = None) -> Dict[str, Any]:
        """Synchronous wrapper for aresume."""
        return asyncio.run(self.aresume(thread_id, decision=decision))


async def run_agent_async(
    question: str,
    csv_path: Optional[Path | str] = None,
    target_jobs: Optional[int] = None,
    thread_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Helper entrypoint returning answer and tool calls."""
    agent = JobSearchAgent(csv_path=csv_path, target_jobs=target_jobs or 1)
    try:
        await agent.initialize()
        return await agent.arun(question, target_jobs=target_jobs, thread_id=thread_id)
    finally:
        await agent.aclose()


def run_agent(
    question: str,
    csv_path: Optional[Path | str] = None,
    target_jobs: Optional[int] = None,
    thread_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Synchronous entrypoint exposed for evals as specified in Spec Section 5.2."""
    return asyncio.run(
        run_agent_async(
            question,
            csv_path=csv_path,
            target_jobs=target_jobs,
            thread_id=thread_id,
        )
    )
