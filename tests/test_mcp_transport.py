"""Unit tests for Firecrawl Streamable HTTP vs stdio fallback MCP loading."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from jobsearchagent import mcp_tools


@pytest.mark.asyncio
async def test_load_mcp_agent_tools_uses_streamable_http_by_default(monkeypatch, tmp_path):
    """Verify Streamable HTTP connection is built when FIRECRAWL_API_KEY is present."""
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-real-test-key-123")
    monkeypatch.delenv("FIRECRAWL_MCP_TRANSPORT", raising=False)

    captured_connections = {}

    class FakeClient:
        def __init__(self, connections):
            captured_connections.update(connections)

        async def get_tools(self):
            t1 = MagicMock()
            t1.name = "jobs_search"
            t1.args_schema = None
            t1.description = "Search jobs"
            t2 = MagicMock()
            t2.name = "save_job_to_csv"
            t2.args_schema = None
            t2.description = "Save job"
            return [t1, t2]

    monkeypatch.setattr(mcp_tools, "MultiServerMCPClient", FakeClient)

    tools = await mcp_tools.load_mcp_agent_tools(
        csv_path=tmp_path / "jobs.csv",
        include_csv_tools=True,
        fixtures_dir=tmp_path / "fixtures",
    )

    assert captured_connections["firecrawl"]["transport"] == "streamable_http"
    assert captured_connections["firecrawl"]["url"] == mcp_tools.DEFAULT_FIRECRAWL_MCP_URL
    assert captured_connections["firecrawl"]["headers"]["Authorization"] == "Bearer fc-real-test-key-123"
    assert captured_connections["jobstore"]["transport"] == "stdio"
    assert {t.name for t in tools} == {"jobs_search", "save_job_to_csv"}


@pytest.mark.asyncio
async def test_load_mcp_agent_tools_offline_stubs_when_no_key_and_no_npx(monkeypatch, tmp_path):
    """Verify pure-Python offline stub tools load cleanly when key and npx are unavailable."""
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.setattr(mcp_tools.shutil, "which", lambda _cmd: None)

    tools = await mcp_tools.load_mcp_agent_tools(
        include_csv_tools=False,
        fixtures_dir=tmp_path / "fixtures",
    )
    assert {t.name for t in tools} == {"firecrawl_scrape", "firecrawl_search", "jobs_search"}


def test_normalize_tool_output_firecrawl_scrape_omits_raw_jd_tail(monkeypatch):
    """Verify Stage 2 firecrawl_scrape returns structured fields without raw JD tail bloat."""
    monkeypatch.setattr(
        mcp_tools,
        "extract_job_details_llm",
        lambda _text: mcp_tools.ParsedJobDetails(
            title="Senior AI Engineer",
            company="Acme AI",
            location="Remote",
            experience_years=3.0,
            experience_level="Mid-Senior",
            required_skills=["Python", "LangGraph", "RAG"],
            summary="Build production agentic workflows.",
        ),
    )

    raw_payload = (
        "Senior AI Engineer at Acme AI\n"
        + ("RAW_JD_FILLER_LINE about generic benefits and legal boilerplate.\n" * 40)
    )
    output = mcp_tools.normalize_tool_output("firecrawl_scrape", raw_payload)

    assert "# **Job Specification: Senior AI Engineer**" in output
    assert "- **Company:** Acme AI" in output
    assert "- **Required Technical Skills:** Python, LangGraph, RAG" in output
    assert "- **Role Summary:** Build production agentic workflows." in output
    assert "## Job Description & Requirements:" not in output
    assert "RAW_JD_FILLER_LINE" not in output


def test_normalize_tool_output_search_returns_top_six_with_compact_summaries():
    """Verify JSON search results include up to 6 compact items and remote is strict bool."""
    import json

    schema = mcp_tools.JobsSearchInput.model_json_schema()
    assert schema["properties"]["remote"]["type"] == "boolean"

    long_desc = "X" * 250
    payload = json.dumps(
        {
            "results": [
                {
                    "title": f"AI Engineer {i}",
                    "company": f"Corp{i}",
                    "location": "Remote",
                    "url": f"https://jobs.example.com/{i}",
                    "description": long_desc,
                }
                for i in range(1, 9)
            ]
        }
    )

    output = mcp_tools.normalize_tool_output("jobs_search", payload)
    assert "Found 6 relevant results:" in output
    assert "6. AI Engineer 6 at Corp6" in output
    assert "7. AI Engineer 7" not in output
    assert ("X" * 121) not in output


def test_normalize_tool_output_extracts_direct_links_from_aggregator_scrape(monkeypatch):
    """Verify scraping an aggregate listing preserves child direct job URLs and flags parent as non-saveable."""
    monkeypatch.setattr(
        mcp_tools,
        "extract_job_details_llm",
        lambda _text: mcp_tools.ParsedJobDetails(
            title="Junior LLM Engineer Jobs",
            required_skills=[],
            summary="Search results listing.",
            is_aggregator_page=True,
        ),
    )

    raw_markdown = "\n".join(
        [
            "# Junior LLM Engineer Jobs (Remote)",
            "- [Junior AI Engineer at Acme AI](/viewjob?jk=abc111)",
            "- [LLM Engineer at NovaLabs](https://uk.indeed.com/viewjob?jk=def222)",
            "- [Privacy Policy](https://uk.indeed.com/legal)",
            "- [All Remote Jobs](https://uk.indeed.com/q-remote-jobs.html)",
        ]
    )

    output = mcp_tools.normalize_tool_output(
        "firecrawl_scrape",
        raw_markdown,
        source_url="https://uk.indeed.com/q-junior-llm-engineer-l-remote-jobs.html",
    )

    assert "Aggregator / Search Listing Page (DO NOT score or save this URL)" in output
    assert "https://uk.indeed.com/viewjob?jk=abc111" in output
    assert "https://uk.indeed.com/viewjob?jk=def222" in output
    assert "Privacy Policy" not in output
    assert "q-remote-jobs.html" not in output


def test_normalize_tool_output_appends_deterministic_skill_match(monkeypatch, tmp_path):
    """Verify firecrawl_scrape attaches deterministic Matched/Missing breakdown when profile_path exists."""
    import json

    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "target_roles": ["AI Engineer", "RAG Engineer"],
                "skills": ["Python", "LangChain", "LangGraph", "FastAPI", "Docker", "AWS", "RAGAS"],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        mcp_tools,
        "extract_job_details_llm",
        lambda _text: mcp_tools.ParsedJobDetails(
            title="Junior AI Engineer",
            company="NovaLabs",
            location="Remote",
            experience_years=1.0,
            experience_level="Junior",
            required_skills=["Python", "LangGraph", "RAG", "Kubernetes"],
            summary="Build agentic RAG pipelines.",
            is_aggregator_page=False,
        ),
    )

    output = mcp_tools.normalize_tool_output(
        "firecrawl_scrape",
        "Junior AI Engineer JD text",
        source_url="https://novalabs.ai/jobs/1",
        profile_path=profile_path,
    )

    assert "Deterministic Skill Match (vs Candidate Profile):" in output
    assert "Matched: Python, LangGraph, RAG" in output
    assert "Missing Required: Kubernetes" in output
