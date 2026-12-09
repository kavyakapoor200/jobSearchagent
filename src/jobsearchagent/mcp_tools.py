"""MCP tool management and fixture caching for Job-Search Agent.

Connects to Firecrawl MCP server via MultiServerMCPClient (Option B) and wraps
search and read tools with a deterministic JSON fixture cache and token-efficient
output normalization to stay well within Groq's 8,000 TPM limit.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

from dotenv import load_dotenv
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import BaseModel, Field

from jobsearchagent.csv_tools import (
    compute_deterministic_job_score,
    is_aggregator_search_url,
)
from jobsearchagent.observability import create_langfuse_handler, observe_span

logger = logging.getLogger("jobsearchagent.mcp_tools")

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=ENV_PATH)
load_dotenv()

DEFAULT_FIXTURES_DIR = Path(__file__).resolve().parents[2] / "data" / "fixtures"


# ---------------------------------------------------------------------------
# Clean Pydantic Input Schemas (to keep prompt tokens under Groq 8000 TPM)
# ---------------------------------------------------------------------------

class FirecrawlScrapeInput(BaseModel):
    """Input for scraping a job posting URL."""
    url: str = Field(description="The direct URL of the job posting to scrape.")


class JobsSearchInput(BaseModel):
    """Input for searching job postings."""
    query: str = Field(description="Job title or search keywords (e.g. 'AI Engineer', 'Python').")
    location: str = Field(default="Remote", description="City or country, or 'Remote'.")
    remote: bool = Field(default=False, description="Set true for remote jobs only, false otherwise.")


class FirecrawlSearchInput(BaseModel):
    """Input for web search."""
    query: str = Field(description="Web search query for job postings or company careers pages.")


class ParsedJobDetails(BaseModel):
    """Structured job specifications extracted from raw job description markdown."""
    title: str = Field(description="Exact Job Title (or page heading if listing page)")
    company: Optional[str] = Field(default=None, description="Company Name")
    location: Optional[str] = Field(default=None, description="Job Location or 'Remote'")
    experience_years: Optional[float] = Field(default=None, description="Minimum years of experience required (e.g. 1.0, 2.5, 3.0, 0 for entry level)")
    experience_max_years: Optional[float] = Field(default=None, description="Maximum years of experience if a range is stated (e.g. 2.0 for '0-2 years')")
    experience_level: Optional[str] = Field(default=None, description="Junior/Entry, Mid-level, Senior, or Lead")
    required_skills: List[str] = Field(
        default_factory=list,
        description=(
            "List of technical skills, frameworks, and tools required by this role — "
            "including skills implied inside prose paragraphs (e.g. 'containerized services' -> Docker, "
            "'retrieval pipelines' -> RAG, 'RESTful APIs' -> REST APIs). Return empty list if none mentioned."
        ),
    )
    summary: str = Field(default="", description="1-2 sentence core responsibilities summary")
    is_aggregator_page: bool = Field(
        default=False,
        description="True ONLY if the page is a multi-job search results directory or category listing rather than a single job posting.",
    )


def extract_job_details_llm(cleaned_markdown: str) -> Optional[ParsedJobDetails]:
    """Stage 2: Fast LLM Structured Extractor using lightweight Groq model."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None

    snippet = cleaned_markdown[:5500]
    with observe_span(
        "stage2-jd-extractor",
        as_type="span",
        input_data={"chars": len(snippet)},
        metadata={"extractor_model": "openai/gpt-oss-20b"},
    ) as span:
        try:
            from langchain_groq import ChatGroq

            llm = ChatGroq(
                model="openai/gpt-oss-20b",
                temperature=0.0,
                groq_api_key=api_key,
            )
            extractor = llm.with_structured_output(ParsedJobDetails)
            handler = create_langfuse_handler()
            invoke_config = {"callbacks": [handler]} if handler is not None else None
            parsed = extractor.invoke(
                "Extract structured job specifications from this job posting. "
                "Include technical skills mentioned both in bullet lists and inside prose paragraphs "
                "(e.g. containerized microservices -> Docker, vector retrieval pipelines -> RAG, "
                "RESTful web services -> REST APIs). Set is_aggregator_page=True only if the text "
                "is a search-results list of many unrelated jobs rather than one specific role:\n\n"
                f"{snippet}",
                config=invoke_config,
            )
            if span is not None and parsed is not None:
                span.update(output=parsed.model_dump())
            return parsed
        except Exception as exc:
            logger.warning("Stage 2 extraction bypassed: %s", exc)
            if span is not None:
                span.update(level="WARNING", status_message=str(exc))
            return None


TOOL_SCHEMAS: Dict[str, tuple[type[BaseModel], str]] = {
    "firecrawl_scrape": (
        FirecrawlScrapeInput,
        "Scrape a specific job posting URL to read its full requirements.",
    ),
    "jobs_search": (
        JobsSearchInput,
        "Search job postings by keywords, title, location, or remote filter.",
    ),
    "firecrawl_search": (
        FirecrawlSearchInput,
        "Search the web for current job postings or company careers pages.",
    ),
}


_NON_JOB_LINK_HINTS = (
    "privacy",
    "terms",
    "cookie",
    "login",
    "signin",
    "sign-in",
    "signup",
    "sign-up",
    "register",
    "pricing",
    "support",
    "help",
    "faq",
    "about-us",
    "contact",
    "facebook.com",
    "twitter.com",
    "x.com/",
    "instagram.com",
    "youtube.com",
)

_JOB_LINK_HINTS = (
    "viewjob",
    "/jobs/view",
    "/job/",
    "/jobs/",
    "/careers/",
    "greenhouse.io",
    "lever.co",
    "workable.com",
    "ashbyhq.com",
    "smartrecruiters.com",
    "myworkdayjobs.com",
    "applyx.in/jobs",
    "engineer",
    "developer",
    "intern",
    "ai",
    "llm",
    "ml",
    "rag",
)


def _extract_direct_job_links_from_markdown(
    raw_markdown: str,
    *,
    base_url: str = "",
    limit: int = 6,
) -> List[Tuple[str, str]]:
    """Extract direct individual job URLs from markdown BEFORE link stripping removes them."""
    if not raw_markdown:
        return []

    candidates: List[Tuple[int, str, str]] = []
    seen_urls: set[str] = set()
    pattern = re.compile(r"(?<!!)\[([^\]]{3,120})\]\(([^)\s]+)\)")

    for match in pattern.finditer(raw_markdown):
        label = re.sub(r"\s+", " ", match.group(1)).strip()
        href = match.group(2).strip().rstrip(".,;")
        if not href or href.startswith("#") or href.startswith("mailto:") or href.startswith("javascript:"):
            continue
        if href.startswith("/") and base_url:
            href = urljoin(base_url, href)
        if not href.startswith(("http://", "https://")):
            continue
        if href in seen_urls or is_aggregator_search_url(href):
            continue

        combined_lower = f"{label} {href}".lower()
        if any(bad in combined_lower for bad in _NON_JOB_LINK_HINTS):
            continue

        score = sum(1 for hint in _JOB_LINK_HINTS if hint in combined_lower)
        if score == 0:
            continue
        seen_urls.add(href)
        candidates.append((score, label, href))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [(label, url) for _, label, url in candidates[:limit]]


def _load_profile_for_match(profile_path: Optional[Path | str] = None) -> Optional[Dict[str, Any]]:
    """Load candidate profile only when explicitly configured via profile_path or JOB_PROFILE_PATH."""
    raw = str(profile_path) if profile_path is not None else os.getenv("JOB_PROFILE_PATH", "").strip()
    if not raw:
        return None
    p = Path(raw)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def normalize_tool_output(
    tool_name: str,
    raw_str: str,
    *,
    source_url: str = "",
    profile_path: Optional[Path | str] = None,
) -> str:
    """Normalize and trim tool outputs to keep token usage well within Groq rate limits."""
    text = raw_str

    if text.startswith("# **Aggregator / Search Listing Page"):
        return text

    # Extract inner text if wrapped in MCP Content blocks
    if text.startswith("[{") and "'text'" in text:
        try:
            parsed_blocks = ast.literal_eval(text)
            if isinstance(parsed_blocks, list) and len(parsed_blocks) > 0 and "text" in parsed_blocks[0]:
                text = parsed_blocks[0]["text"]
        except Exception:
            pass

    # Handle structured JSON outputs
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            items = data.get("results") or data.get("data") or data.get("web") or []
            if isinstance(items, list) and items:
                top_items = items[:6]
                lines = [f"Found {len(top_items)} relevant results:"]
                for i, it in enumerate(top_items, 1):
                    title = it.get("title") or it.get("name") or "Unknown Title"
                    company = it.get("company") or it.get("employer") or ""
                    company_str = f" at {company}" if company else ""
                    location = it.get("location") or "Location not specified"
                    url = it.get("url") or ""
                    desc = (it.get("description") or it.get("snippet") or "")[:120].replace("\n", " ")
                    entry = f"{i}. {title}{company_str} ({location})\n   URL: {url}\n   Summary: {desc}..."
                    if is_aggregator_search_url(url):
                        entry += "\n   Note: Listing/search page — scrape to extract direct job links inside (do NOT save this parent URL)."
                    lines.append(entry)
                return "\n".join(lines)
            elif "markdown" in data and data["markdown"]:
                text = str(data["markdown"])
            elif "summary" in data and data["summary"]:
                text = str(data["summary"])
            elif "text" in data and data["text"]:
                text = str(data["text"])
            elif "metadata" in data and isinstance(data["metadata"], dict):
                desc = data["metadata"].get("description") or data["metadata"].get("title") or ""
                if desc:
                    text = f"Job summary: {desc}"
    except Exception:
        pass

    # Extract direct job links BEFORE stripping markdown links (critical for aggregate listing pages)
    extracted_job_links = (
        _extract_direct_job_links_from_markdown(text, base_url=source_url)
        if tool_name == "firecrawl_scrape"
        else []
    )

    # Stage 1: Regex Border Sanitation (The Broom)
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    # Strip footer boilerplate (similar jobs, privacy policy, copyright)
    text = re.split(r"(?i)\n(?:##?\s*(?:similar jobs|about the company|privacy policy|why join))", text)[0]
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    clean_text = text[:5500]

    if tool_name == "firecrawl_scrape":
        url_is_aggregator = is_aggregator_search_url(source_url)
        # Stage 2: Fast LLM Structured Extractor (The Brain)
        parsed = extract_job_details_llm(clean_text)

        if url_is_aggregator or (parsed is not None and parsed.is_aggregator_page):
            heading = parsed.title if (parsed and parsed.title) else "Job Search Results"
            lines = [
                f"# **Aggregator / Search Listing Page (DO NOT score or save this URL): {heading}**",
                f"- **Listing URL:** {source_url or 'Unknown'}",
            ]
            if extracted_job_links:
                lines.append("- **Direct Job Postings Found Inside:**")
                for idx, (job_label, job_url) in enumerate(extracted_job_links, 1):
                    lines.append(f"  {idx}. {job_label} | URL: {job_url}")
                lines.append("- **Next Step:** Scrape one or more of the direct job URLs above to read the full JD and evaluate it.")
            else:
                lines.append("- **Next Step:** No direct individual job links were exposed on this listing page. Search for or scrape a direct job posting URL instead.")
            return "\n".join(lines)

        if parsed and parsed.title:
            skills_str = ", ".join(parsed.required_skills) if parsed.required_skills else "None explicitly listed"
            exp_str = f"{parsed.experience_years} years" if parsed.experience_years is not None else "Not explicitly stated"
            if parsed.experience_level:
                exp_str += f" ({parsed.experience_level})"

            spec_lines = [
                f"# **Job Specification: {parsed.title}**",
                f"- **Company:** {parsed.company or 'Not specified'}",
                f"- **Location:** {parsed.location or 'Not specified'}",
                f"- **Experience Required:** {exp_str}",
                f"- **Required Technical Skills:** {skills_str}",
                f"- **Role Summary:** {parsed.summary}",
            ]

            profile = _load_profile_for_match(profile_path=profile_path)
            if profile is not None:
                scored = compute_deterministic_job_score(
                    title=parsed.title,
                    location=parsed.location,
                    experience_years=parsed.experience_years,
                    experience_max_years=parsed.experience_max_years,
                    experience_level=parsed.experience_level,
                    required_skills=parsed.required_skills,
                    profile=profile,
                )
                matched = scored["matched_skills"]
                missing = scored["missing_skills"]
                bd = scored["breakdown"]
                matched_disp = ", ".join(matched) if matched else "None"
                missing_disp = ", ".join(missing) if missing else "None"
                spec_lines.append(
                    f"- **Deterministic Skill Match (vs Candidate Profile):** Matched: {matched_disp} | Missing Required: {missing_disp}"
                )
                spec_lines.append(
                    f"- **Deterministic Match Score (Python Formula):** {scored['match_score']}/100 "
                    f"(Role: {bd['role']}/15, Experience: {bd['experience']}/15, Location: {bd['location']}/10, Skills: {bd['skills']}/60)"
                )

            return "\n".join(spec_lines)

    return clean_text


def wrap_cached_tool(
    tool: BaseTool,
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
    profile_path: Optional[Path | str] = None,
) -> BaseTool:
    """Wraps an MCP tool with JSON fixture caching and compact schemas to prevent burning API credits."""
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_path(kwargs: Dict[str, Any]) -> Path:
        content = json.dumps({"tool": tool.name, "args": kwargs}, sort_keys=True, default=str)
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
        slug = ""
        for key in ("query", "url", "q"):
            if key in kwargs:
                slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(kwargs[key]))[:25] + "_"
                break
        return fixtures_dir / f"{tool.name}_{slug}{digest}.json"

    async def _arun(**kwargs: Any) -> str:
        cache_file = _get_cache_path(kwargs)
        source_url = str(kwargs.get("url") or "")
        if cache_file.exists():
            print(f"  [CACHE HIT] Loaded fixture: {cache_file.name}")
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            res = data.get("result", "")
            return normalize_tool_output(
                tool.name,
                res,
                source_url=source_url,
                profile_path=profile_path,
            )

        print(f"  [CACHE MISS] Calling live tool {tool.name}...")
        raw_result = await tool.ainvoke(kwargs)
        raw_result_str = str(raw_result)

        # Normalize and trim to prevent token limits
        normalized_result = normalize_tool_output(
            tool.name,
            raw_result_str,
            source_url=source_url,
            profile_path=profile_path,
        )

        cache_file.write_text(
            json.dumps({"tool": tool.name, "args": kwargs, "result": normalized_result}, indent=2),
            encoding="utf-8",
        )
        print(f"  [CACHE SAVED] Saved to: {cache_file.name}")
        return normalized_result

    def _run(**kwargs: Any) -> str:
        return asyncio.run(_arun(**kwargs))

    schema_tuple = TOOL_SCHEMAS.get(tool.name)
    args_schema = schema_tuple[0] if schema_tuple else tool.args_schema
    description = schema_tuple[1] if schema_tuple else tool.description

    return StructuredTool(
        name=tool.name,
        description=description,
        args_schema=args_schema,
        func=_run,
        coroutine=_arun,
    )


DEFAULT_FIRECRAWL_MCP_URL = "https://mcp.firecrawl.dev/v2/mcp"


def _build_offline_firecrawl_stubs() -> List[BaseTool]:
    """Fallback tools when neither FIRECRAWL_API_KEY nor npx is available (fixture cache replay only)."""
    stubs: List[BaseTool] = []
    for name, (schema, desc) in TOOL_SCHEMAS.items():
        async def _offline_coro(_tool_name: str = name, **kwargs: Any) -> str:
            raise RuntimeError(
                f"Live tool '{_tool_name}' unavailable without FIRECRAWL_API_KEY or matching fixture cache."
            )

        def _offline_func(_tool_name: str = name, **kwargs: Any) -> str:
            raise RuntimeError(
                f"Live tool '{_tool_name}' unavailable without FIRECRAWL_API_KEY or matching fixture cache."
            )

        stubs.append(
            StructuredTool(
                name=name,
                description=desc,
                args_schema=schema,
                func=_offline_func,
                coroutine=_offline_coro,
            )
        )
    return stubs


async def load_mcp_agent_tools(
    csv_path: Optional[Path | str] = None,
    include_csv_tools: bool = True,
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
    target_firecrawl_tools: Optional[set[str]] = None,
    firecrawl_transport: Optional[str] = None,
    profile_path: Optional[Path | str] = None,
) -> List[BaseTool]:
    """Connect to Firecrawl MCP (Streamable HTTP by default) and JobStore FastMCP (stdio)."""
    api_key = os.getenv("FIRECRAWL_API_KEY", "").strip()
    requested_transport = (
        firecrawl_transport
        or os.getenv("FIRECRAWL_MCP_TRANSPORT", "streamable_http")
    ).strip().lower()
    firecrawl_url = os.getenv("FIRECRAWL_MCP_URL", DEFAULT_FIRECRAWL_MCP_URL).strip()

    needed_env_keys = {
        "PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC",
        "TEMP", "TMP", "APPDATA", "LOCALAPPDATA", "HOME", "USERPROFILE", "NODE_PATH"
    }

    connections: Dict[str, Any] = {}
    offline_stubs: List[BaseTool] = []

    use_http = requested_transport in ("http", "streamable_http", "streamable-http")
    if use_http and api_key and not api_key.startswith("fc-your_"):
        logger.info("Connecting to Firecrawl MCP via Streamable HTTP (%s)", firecrawl_url)
        connections["firecrawl"] = {
            "transport": "streamable_http",
            "url": firecrawl_url,
            "headers": {"Authorization": f"Bearer {api_key}"},
        }
    else:
        npx_path = shutil.which("npx")
        if npx_path:
            mcp_env = {k: v for k, v in os.environ.items() if k.upper() in needed_env_keys}
            if api_key:
                mcp_env["FIRECRAWL_API_KEY"] = api_key
            logger.info("Connecting to Firecrawl MCP via stdio fallback (%s -y firecrawl-mcp)", npx_path)
            connections["firecrawl"] = {
                "transport": "stdio",
                "command": npx_path,
                "args": ["-y", "firecrawl-mcp"],
                "env": mcp_env,
            }
        else:
            logger.warning("FIRECRAWL_API_KEY missing and npx unavailable; using fixture-only stubs.")
            offline_stubs = _build_offline_firecrawl_stubs()

    if include_csv_tools:
        jobstore_env = {k: v for k, v in os.environ.items() if k.upper() in needed_env_keys}
        if csv_path:
            jobstore_env["JOB_CSV_PATH"] = str(csv_path)
        resolved_profile = str(profile_path) if profile_path else os.getenv("JOB_PROFILE_PATH", "").strip()
        if resolved_profile:
            jobstore_env["JOB_PROFILE_PATH"] = resolved_profile
        logger.info("Spawning JobStore FastMCP subprocess: %s -m jobsearchagent.mcp_jobstore_server (stdio)", sys.executable)
        connections["jobstore"] = {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "jobsearchagent.mcp_jobstore_server"],
            "env": jobstore_env,
        }

    raw_tools: List[BaseTool] = list(offline_stubs)
    if connections:
        client = MultiServerMCPClient(connections=connections)
        raw_tools.extend(await client.get_tools())

    if target_firecrawl_tools is None:
        target_firecrawl_tools = {"firecrawl_search", "firecrawl_scrape", "jobs_search"}

    tools: List[BaseTool] = []
    for t in raw_tools:
        if t.name in target_firecrawl_tools:
            tools.append(wrap_cached_tool(t, fixtures_dir=fixtures_dir, profile_path=profile_path))
        elif t.name in ("save_job_to_csv", "read_saved_jobs"):
            tools.append(t)

    return tools


async def load_firecrawl_mcp_tools(
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
    target_tools: Optional[set[str]] = None,
) -> List[BaseTool]:
    """Backward-compatible loader for Firecrawl MCP tools only."""
    return await load_mcp_agent_tools(
        include_csv_tools=False,
        fixtures_dir=fixtures_dir,
        target_firecrawl_tools=target_tools,
    )
