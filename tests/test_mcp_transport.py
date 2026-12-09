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


def test_normalize_tool_output_search_returns_top_ten_nested_and_filters_social():
    """Verify nested data.web unwrapping, social noise filtering, top-10 cap, and strict bool."""
    import json

    schema = mcp_tools.JobsSearchInput.model_json_schema()
    assert schema["properties"]["remote"]["type"] == "boolean"

    long_desc = "X" * 250
    web_items = [
        {
            "title": "Instagram Reel Noise",
            "url": "https://www.instagram.com/reel/abc/",
            "description": "Not a job",
        }
    ] + [
        {
            "title": f"AI Engineer {i}",
            "company": f"Corp{i}",
            "location": "Remote",
            "url": f"https://jobs.example.com/{i}",
            "description": long_desc,
        }
        for i in range(1, 13)
    ]
    payload = json.dumps({"success": True, "data": {"web": web_items}})

    output = mcp_tools.normalize_tool_output("firecrawl_search", payload)
    assert "Found 10 relevant results:" in output
    assert "10. AI Engineer 10 at Corp10" in output
    assert "11. AI Engineer 11" not in output
    assert "instagram.com" not in output
    assert ("X" * 121) not in output


@pytest.mark.asyncio
async def test_wrap_cached_tool_passes_limit_10_when_supported(tmp_path):
    """Verify wrap_cached_tool injects limit=10 when upstream schema exposes 'limit'."""
    from langchain_core.tools import tool

    captured = {}

    @tool
    def firecrawl_search(query: str, limit: int = 5) -> str:
        """Search web."""
        captured["query"] = query
        captured["limit"] = limit
        return '{"results": [{"title": "AI Eng", "url": "https://jobs.example.com/1", "description": "Python"}]}'

    wrapped = mcp_tools.wrap_cached_tool(firecrawl_search, fixtures_dir=tmp_path)
    out = await wrapped.ainvoke({"query": "AI Engineer"})
    assert captured["limit"] == 10
    assert "https://jobs.example.com/1" in out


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
    assert "**Deterministic Match Score (Python Formula):** 85/100" in output
    assert "(Role: 15/15, Experience: 15/15, Location: 10/10, Skills: 45/60)" in output


def test_compute_deterministic_job_score_formula_and_edge_cases():
    """Verify fixed 100-pt formula (Role 15 + Exp 15 + Loc 10 + Skills 60 with min denom 4 and neutral 8 exp)."""
    from jobsearchagent.csv_tools import compute_deterministic_job_score

    profile = {
        "target_roles": ["AI Engineer", "LLM Engineer", "RAG Engineer"],
        "skills": ["Python", "LangChain", "LangGraph", "FastAPI", "Docker", "AWS", "RAGAS"],
        "years_experience": 0.7,
        "max_experience_years": 2.5,
        "locations": ["Chennai", "Remote"],
    }

    # 1. 1-skill JD must NOT inflate to 100/100 (uses min denominator 4 => 1/4 * 60 = 15)
    one_skill = compute_deterministic_job_score(
        title="Junior LLM Engineer",
        location="Remote",
        experience_years=0.0,
        experience_max_years=2.0,
        required_skills=["Python"],
        profile=profile,
    )
    assert one_skill["breakdown"] == {"role": 15, "experience": 15, "location": 10, "skills": 15}
    assert one_skill["match_score"] == 55

    # 2. 0-skill vague JD + unstated experience (no Junior/Senior tag) => neutral 8 exp + 0 skills = 33
    zero_skill = compute_deterministic_job_score(
        title="AI Engineer",
        location="Chennai, India",
        experience_years=None,
        required_skills=[],
        profile=profile,
    )
    assert zero_skill["breakdown"] == {"role": 15, "experience": 8, "location": 10, "skills": 0}
    assert zero_skill["match_score"] == 33

    # 3. 3+ yrs experience scores 0 for experience; partial ML role scores 7; 4/4 skills = 60
    senior_ml = compute_deterministic_job_score(
        title="ML Platform Engineer",
        location="Berlin, Germany",
        experience_years=3.0,
        required_skills=["Python", "FastAPI", "Docker", "AWS"],
        profile=profile,
    )
    assert senior_ml["breakdown"] == {"role": 7, "experience": 0, "location": 0, "skills": 60}
    assert senior_ml["match_score"] == 67

    # 4. Full match across all 4 dimensions => 100/100
    perfect = compute_deterministic_job_score(
        title="Junior RAG Engineer",
        location="Remote",
        experience_years=0.0,
        experience_max_years=1.5,
        required_skills=["Python", "LangGraph", "FastAPI", "RAG"],
        profile=profile,
    )
    assert perfect["match_score"] == 100
    assert perfect["missing_skills"] == []


def test_normalize_tool_output_option_a_merges_full_jd_regex_and_20b_semantic(monkeypatch):
    """Verify Option A runs both full-JD regex and 20B, preserves bottom-of-page exp, and dedupes skills."""
    llm_called = False

    def fake_20b(_text):
        nonlocal llm_called
        llm_called = True
        return mcp_tools.ParsedJobDetails(
            title="AI Data Engineer",
            company="Blue Machines AI",
            location="Bengaluru",
            experience_years=None,  # simulates 20B missing exp below trim window
            required_skills=["python", "Speech-signal processing", "Indic text normalization"],
            summary="Build speech and Indic language data pipelines.",
        )

    monkeypatch.setattr(mcp_tools, "extract_job_details_llm", fake_20b)

    long_intro = "We are building next-generation voice AI systems.\n" * 160  # > 7,500 chars
    raw_jd = (
        "# AI Data Engineer\n"
        "at Blue Machines AI\n"
        "Bengaluru, India\n\n"
        + long_intro
        + "\n### What we're looking for\n"
        "- 3+ years software engineering or 1–2 years building data pipelines.\n"
        "- Strong Python, FastAPI, REST APIs, Hugging Face, LangChain, Docker, CI/CD, and C++.\n"
    )

    output = mcp_tools.normalize_tool_output(
        "firecrawl_scrape",
        raw_jd,
        source_url="https://jobs.workable.com/view/abc",
    )

    assert llm_called is True
    assert "# **Job Specification: AI Data Engineer**" in output
    assert "- **URL:** https://jobs.workable.com/view/abc" in output
    assert "- **Company:** Blue Machines AI" in output
    assert "- **Location:** Bengaluru" in output
    assert "- **Experience Required:** 1–2 years" in output  # from full-JD regex (picked smallest)
    assert "Speech-signal processing" in output  # semantic from 20B
    assert "FastAPI" in output  # regex from bottom of JD
    assert "C++" in output
    assert "Build speech and Indic language data pipelines." in output
    # Python and python should dedupe to single entry
    skills_line = [ln for ln in output.splitlines() if ln.startswith("- **Required Technical Skills:**")][0]
    assert skills_line.lower().count("python") == 1


@pytest.mark.asyncio
async def test_scrape_rejects_expired_or_restricted_pages_without_caching(tmp_path):
    """Verify expired/restricted scrapes return Skip directive and are not written to fixture cache."""
    from langchain_core.tools import tool

    @tool
    def firecrawl_scrape(url: str) -> str:
        """Scrape URL."""
        if "expired" in url:
            return "Sorry, this job is no longer accepting applications."
        raise RuntimeError("Firecrawl can't scrape this site because it is currently not supported.")

    wrapped = mcp_tools.wrap_cached_tool(firecrawl_scrape, fixtures_dir=tmp_path)

    res1 = await wrapped.ainvoke({"url": "https://example.com/jobs/expired-role"})
    assert "Scrape Rejected / Restricted (Skip This URL)" in res1
    assert "no longer accepting applications" in res1.lower()

    res2 = await wrapped.ainvoke({"url": "https://www.linkedin.com/jobs/view/123"})
    assert "Scrape Rejected / Restricted (Skip This URL)" in res2
    assert "currently not supported" in res2.lower()
    assert list(tmp_path.glob("*.json")) == []


def test_extract_experience_freshers_and_seniority():
    """Verify freshers -> 0-1 yrs and Senior title seniority extraction."""
    det = mcp_tools.extract_job_details_regex(
        "Senior AI Engineer at NovaLabs\nRemote\nFreshers welcome; Python and RAG required."
    )
    assert det.title == "Senior AI Engineer"
    assert det.company == "NovaLabs"
    assert det.location == "Remote"
    assert det.experience_level == "Senior"
    assert det.experience_years == 0.0
    assert det.experience_max_years == 1.0
    assert "Python" in det.required_skills
    assert "RAG" in det.required_skills


def test_extract_job_details_llm_retries_on_429(monkeypatch):
    """Verify 20B fallback extractor retries on 429 with 1s, 2s, 4s backoff."""
    import langchain_groq

    sleep_calls = []
    attempts = 0

    class FakeExtractor:
        def invoke(self, _prompt, config=None):
            nonlocal attempts
            attempts += 1
            if attempts <= 2:
                raise RuntimeError("Error code: 429 - rate_limit_exceeded")
            return mcp_tools.ParsedJobDetails(
                title="AI Engineer",
                required_skills=["Python"],
                summary="Build AI apps.",
            )

    class FakeChatGroq:
        def __init__(self, **_kwargs):
            pass

        def with_structured_output(self, _schema):
            return FakeExtractor()

    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    monkeypatch.setattr(langchain_groq, "ChatGroq", FakeChatGroq)
    monkeypatch.setattr(mcp_tools.time, "sleep", lambda s: sleep_calls.append(s))

    res = mcp_tools.extract_job_details_llm("Cookie Policy\nApply Now\nSome unstructured JD text")
    assert res is not None
    assert res.title == "AI Engineer"
    assert attempts == 3
    assert sleep_calls == [1.0, 2.0]


def test_normalize_tool_output_ranks_urls_by_tier_without_dropping():
    """Verify Tier 1 (company/ATS) -> Tier 2 (direct board) -> Tier 3 (listing) ordering keeps all valid links."""
    import json

    payload = json.dumps(
        {
            "results": [
                {
                    "title": "Indeed Search List",
                    "url": "https://uk.indeed.com/q-ai-engineer-jobs.html",
                    "description": "Search list",
                },
                {
                    "title": "Direct Indeed Job",
                    "url": "https://in.indeed.com/viewjob?jk=abc111",
                    "description": "Direct posting",
                },
                {
                    "title": "Company Career Job",
                    "url": "https://acme.ai/careers/ai-engineer",
                    "description": "Direct company career",
                },
                {
                    "title": "Workable ATS Job",
                    "url": "https://jobs.workable.com/view/xyz123/ai-engineer",
                    "description": "Workable ATS",
                },
            ]
        }
    )

    output = mcp_tools.normalize_tool_output("firecrawl_search", payload)
    assert "Found 4 relevant results:" in output
    pos_company = output.index("https://acme.ai/careers/ai-engineer")
    pos_workable = output.index("https://jobs.workable.com/view/xyz123/ai-engineer")
    pos_direct_indeed = output.index("https://in.indeed.com/viewjob?jk=abc111")
    pos_list_indeed = output.index("https://uk.indeed.com/q-ai-engineer-jobs.html")

    assert pos_company < pos_direct_indeed < pos_list_indeed
    assert pos_workable < pos_direct_indeed < pos_list_indeed
