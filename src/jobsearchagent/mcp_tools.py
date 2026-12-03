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
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import BaseModel, Field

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
    location: Optional[str] = Field(default="Remote", description="City or country, or 'Remote'.")
    remote: Optional[bool] = Field(default=None, description="Set True for remote jobs only.")


class FirecrawlSearchInput(BaseModel):
    """Input for web search."""
    query: str = Field(description="Web search query for job postings or company careers pages.")


class ParsedJobDetails(BaseModel):
    """Structured job specifications extracted from raw job description markdown."""
    title: str = Field(description="Exact Job Title")
    company: Optional[str] = Field(default=None, description="Company Name")
    location: Optional[str] = Field(default=None, description="Job Location or 'Remote'")
    experience_years: Optional[float] = Field(default=None, description="Minimum years of experience required (e.g. 1.0, 2.5, 3.0, 0 for entry level)")
    experience_level: Optional[str] = Field(default=None, description="Junior/Entry, Mid-level, Senior, or Lead")
    required_skills: List[str] = Field(default_factory=list, description="List of explicitly required technical skills and tools")
    summary: str = Field(default="", description="1-2 sentence core responsibilities summary")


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
                f"Extract structured job specifications from this job posting:\n\n{snippet}",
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


def normalize_tool_output(tool_name: str, raw_str: str) -> str:
    """Normalize and trim tool outputs to keep token usage well within Groq rate limits."""
    text = raw_str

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
                lines = [f"Found {len(items[:3])} relevant results:"]
                for i, it in enumerate(items[:3], 1):
                    title = it.get("title") or it.get("name") or "Unknown Title"
                    company = it.get("company") or it.get("employer") or ""
                    company_str = f" at {company}" if company else ""
                    location = it.get("location") or "Location not specified"
                    url = it.get("url") or ""
                    desc = (it.get("description") or it.get("snippet") or "")[:180].replace("\n", " ")
                    lines.append(f"{i}. {title}{company_str} ({location})\n   URL: {url}\n   Summary: {desc}...")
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

    # Stage 1: Regex Border Sanitation (The Broom)
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    # Strip footer boilerplate (similar jobs, privacy policy, copyright)
    text = re.split(r"(?i)\n(?:##?\s*(?:similar jobs|about the company|privacy policy|why join))", text)[0]
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    clean_text = text[:5500]

    if tool_name == "firecrawl_scrape":
        # Stage 2: Fast LLM Structured Extractor (The Brain)
        parsed = extract_job_details_llm(clean_text)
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
                "\n---",
                "## Job Description & Requirements:",
                clean_text[:2500],
            ]
            return "\n".join(spec_lines)

    return clean_text


def wrap_cached_tool(tool: BaseTool, fixtures_dir: Path = DEFAULT_FIXTURES_DIR) -> BaseTool:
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
        if cache_file.exists():
            print(f"  [CACHE HIT] Loaded fixture: {cache_file.name}")
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            res = data.get("result", "")
            return normalize_tool_output(tool.name, res)

        print(f"  [CACHE MISS] Calling live tool {tool.name}...")
        raw_result = await tool.ainvoke(kwargs)
        raw_result_str = str(raw_result)

        # Normalize and trim to prevent token limits
        normalized_result = normalize_tool_output(tool.name, raw_result_str)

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
            tools.append(wrap_cached_tool(t, fixtures_dir=fixtures_dir))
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
