"""Unit and integration tests for Unified RunGuard in JobSearchAgent."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.tools import tool

from jobsearchagent.agent import (
    DuplicateCallBlocker,
    JobSearchAgent,
    RunGuard,
    extract_requested_jobs_count,
)


def test_extract_requested_jobs_count():
    """Verify query parsing correctly extracts requested job counts or flags unbounded requests."""
    assert extract_requested_jobs_count("Find junior AI engineer in Bengaluru") == 1
    assert extract_requested_jobs_count("Find 10 AI jobs in Remote") == 10
    assert extract_requested_jobs_count("Find 25 LLM engineer roles") == 25
    assert extract_requested_jobs_count("Find 5 positions in Hyderabad") == 5
    assert extract_requested_jobs_count("Search all jobs for RAG engineer") == 999
    assert extract_requested_jobs_count("Get every job available") == 999


def test_runguard_initialization_and_dynamic_steps():
    """Verify dynamic step scaling and HITL budget caps."""
    # 1 job requested
    guard_1 = RunGuard(target_jobs=1)
    assert guard_1.requested_jobs == 1
    assert guard_1.capped_jobs == 1
    assert guard_1.max_steps == 8
    assert not guard_1.requires_hitl_expansion

    # 5 jobs requested
    guard_5 = RunGuard(target_jobs=5)
    assert guard_5.requested_jobs == 5
    assert guard_5.capped_jobs == 5
    assert guard_5.max_steps == 12  # max(8, int(5 * 2.5)) = 12
    assert not guard_5.requires_hitl_expansion

    # 10 jobs requested
    guard_10 = RunGuard(target_jobs=10)
    assert guard_10.requested_jobs == 10
    assert guard_10.capped_jobs == 10
    assert guard_10.max_steps == 25  # max(8, int(10 * 2.5)) = 25
    assert not guard_10.requires_hitl_expansion

    # 25 jobs requested -> HITL cap triggers at 10
    guard_25 = RunGuard(target_jobs=25)
    assert guard_25.requested_jobs == 25
    assert guard_25.capped_jobs == 10
    assert guard_25.max_steps == 25
    assert guard_25.requires_hitl_expansion
    hitl_status = guard_25.get_hitl_status()
    assert hitl_status["requires_expansion"] is True
    assert hitl_status["capped_jobs"] == 10
    assert hitl_status["requested_jobs"] == 25


@pytest.mark.asyncio
async def test_runguard_deduplication():
    """Verify duplicate tool calls with identical arguments are intercepted and returned from cache."""
    call_counter = 0

    @tool
    def sample_search(query: str) -> str:
        """Search tool for testing."""
        nonlocal call_counter
        call_counter += 1
        return f"Results for: {query} (call #{call_counter})"

    guard = RunGuard()
    guarded_tool = guard.wrap_tool(sample_search)

    # First call
    res1 = await guarded_tool.ainvoke({"query": "python ai"})
    assert "call #1" in res1
    assert call_counter == 1

    # Identical call -> must be intercepted
    res2 = await guarded_tool.ainvoke({"query": "python ai"})
    assert "call #1" in res2  # returns cached result
    assert call_counter == 1  # underlying tool was NOT called again

    # Different call
    res3 = await guarded_tool.ainvoke({"query": "django engineer"})
    assert "call #2" in res3
    assert call_counter == 2

    # Reset cache
    guard.reset()
    res4 = await guarded_tool.ainvoke({"query": "python ai"})
    assert "call #3" in res4
    assert call_counter == 3


@pytest.mark.asyncio
async def test_runguard_tpm_pacing(monkeypatch):
    """Verify rolling 60s sliding window records usage and paces when approaching TPM limit."""
    guard = RunGuard(tpm_limit=2000, tpm_safety_buffer=500)  # threshold = 1500 tokens
    mock_sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", mock_sleep)

    # Record 1000 tokens (usage = 1000 <= 1500)
    guard.record_tokens(1000)
    assert len(guard.token_window) == 1

    # pace_tokens with 200 estimated tokens (total 1200 <= 1500) -> should not sleep
    await guard.pace_tokens(estimated_tokens=200)
    assert mock_sleep.call_count == 0

    # Record another 400 tokens (usage = 1400)
    guard.record_tokens(400)

    # Next check with 300 tokens pushes total to 1700 > 1500 -> triggers pacing cooldown
    await guard.pace_tokens(estimated_tokens=300)
    assert mock_sleep.call_count == 1
    # Slept for positive cooldown time <= 15s
    slept_duration = mock_sleep.call_args[0][0]
    assert 0 < slept_duration <= 15.0


def test_backwards_compatibility():
    """Verify DuplicateCallBlocker is an alias of RunGuard and agent maintains legacy attributes."""
    assert DuplicateCallBlocker is RunGuard
    agent = JobSearchAgent()
    assert hasattr(agent, "duplicate_blocker")
    assert hasattr(agent, "runguard")
    assert hasattr(agent, "checkpointer")
    assert hasattr(agent, "aresume")
    assert hasattr(agent, "resume")


@pytest.mark.asyncio
async def test_runguard_langgraph_native_interrupt_and_resume():
    """Verify RunGuard save_job_to_csv integrates with LangGraph interrupt and Command(resume)."""
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command
    from typing_extensions import TypedDict

    saved_jobs = []

    @tool
    def save_job_to_csv(title: str, company: str) -> str:
        """Save job to CSV."""
        saved_jobs.append({"title": title, "company": company})
        return f"Saved {title} at {company}"

    guard = RunGuard(require_save_approval=True)
    guarded_save = guard.wrap_tool(save_job_to_csv)

    class SimpleState(TypedDict):
        query: str
        result: str

    async def tool_node(state: SimpleState):
        res = await guarded_save.ainvoke({"title": "AI Engineer", "company": "Acme"})
        return {"result": res}

    builder = StateGraph(SimpleState)
    builder.add_node("save_node", tool_node)
    builder.add_edge(START, "save_node")
    builder.add_edge("save_node", END)

    checkpointer = MemorySaver()
    graph = builder.compile(checkpointer=checkpointer)

    thread_id = "test-thread-101"
    config = {"configurable": {"thread_id": thread_id}}

    # 1. Run until interrupt
    output1 = await graph.ainvoke({"query": "save job"}, config=config)
    assert "__interrupt__" in output1
    interrupt_payload = output1["__interrupt__"][0].value
    assert interrupt_payload["action"] == "save_job_to_csv"
    assert "AI Engineer" in interrupt_payload["prompt"]
    assert len(saved_jobs) == 0  # Not saved yet

    # 2. Resume with user approval
    output2 = await graph.ainvoke(Command(resume={"approved": True}), config=config)
    assert len(saved_jobs) == 1
    assert saved_jobs[0]["title"] == "AI Engineer"
    assert "Saved AI Engineer at Acme" in output2["result"]


@pytest.mark.asyncio
async def test_runguard_langgraph_native_interrupt_rejection():
    """Verify user can decline save via Command(resume={'approved': False})."""
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command
    from typing_extensions import TypedDict

    saved_jobs = []

    @tool
    def save_job_to_csv(title: str, company: str) -> str:
        """Save job to CSV."""
        saved_jobs.append({"title": title, "company": company})
        return f"Saved {title} at {company}"

    guard = RunGuard(require_save_approval=True)
    guarded_save = guard.wrap_tool(save_job_to_csv)

    class SimpleState(TypedDict):
        result: str

    async def tool_node(state: SimpleState):
        res = await guarded_save.ainvoke({"title": "Senior AI Lead", "company": "BigCorp"})
        return {"result": res}

    builder = StateGraph(SimpleState)
    builder.add_node("save_node", tool_node)
    builder.add_edge(START, "save_node")
    builder.add_edge("save_node", END)

    graph = builder.compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "test-thread-102"}}

    # Trigger interrupt
    output1 = await graph.ainvoke({}, config=config)
    assert "__interrupt__" in output1

    # Human says NO
    output2 = await graph.ainvoke(Command(resume={"approved": False}), config=config)
    assert len(saved_jobs) == 0  # Rejected, not saved
    assert "Save aborted by user" in output2["result"]


def test_compact_messages_for_groq_preserves_recent_and_urls():
    """Verify pre_model_hook compaction keeps small runs untouched and preserves key fields on large runs."""
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from jobsearchagent.agent import compact_messages_for_groq

    # 1. Small history (<= 4800 estimated tokens) stays untouched
    small_msgs = [
        HumanMessage(content="Find remote AI jobs"),
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "jobs_search", "args": {}}]),
        ToolMessage(content="Title: AI Engineer | https://example.com/1", tool_call_id="c1"),
    ]
    assert compact_messages_for_groq(small_msgs, system_prompt="short prompt") == small_msgs

    # 2. Oversized history (> 4800 tokens) compacts older ToolMessages while preserving recent 2 + URLs/IDs
    filler = "Detailed boilerplate text about company perks and culture. " * 140
    old_tool_1 = (
        "# **Job Specification: Founding AI Engineer**\n"
        "- **Company:** NovaLabs\n"
        "- **URL:** https://novalabs.ai/careers/ai-eng\n"
        + filler
    )
    old_tool_2 = (
        "Result 1: ML Platform Engineer at Zenith\n"
        "URL: https://zenith.io/jobs/ml-platform\n"
        + filler
    )
    recent_tool_1 = "Recent tool output 1: compact summary for role A " + ("details " * 40)
    recent_tool_2 = "Recent tool output 2: https://latest.dev/role " + ("details " * 40)

    large_msgs = [
        HumanMessage(content="Find me top 3 AI Engineer roles"),
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "firecrawl_scrape", "args": {}}]),
        ToolMessage(content=old_tool_1, tool_call_id="c1"),
        AIMessage(content="", tool_calls=[{"id": "c2", "name": "jobs_search", "args": {}}]),
        ToolMessage(content=old_tool_2, tool_call_id="c2"),
        AIMessage(content="", tool_calls=[{"id": "c3", "name": "firecrawl_scrape", "args": {}}]),
        ToolMessage(content=recent_tool_1, tool_call_id="c3"),
        AIMessage(content="", tool_calls=[{"id": "c4", "name": "firecrawl_scrape", "args": {}}]),
        ToolMessage(content=recent_tool_2, tool_call_id="c4"),
    ]

    compacted = compact_messages_for_groq(
        large_msgs,
        system_prompt="System instructions",
        max_input_tokens=4800,
        keep_recent_tool_messages=2,
    )

    assert len(compacted) == len(large_msgs)
    assert compacted[0].content == "Find me top 3 AI Engineer roles"
    assert compacted[2].tool_call_id == "c1"
    assert compacted[4].tool_call_id == "c2"
    assert len(compacted[2].content) < len(old_tool_1)
    assert len(compacted[4].content) < len(old_tool_2)
    assert "Founding AI Engineer" in compacted[2].content
    assert "https://novalabs.ai/careers/ai-eng" in compacted[2].content
    assert "https://zenith.io/jobs/ml-platform" in compacted[4].content
    assert compacted[6].content == recent_tool_1
    assert compacted[8].content == recent_tool_2


def test_build_run_config_accounts_for_pre_model_hook_steps():
    """Verify recursion_limit scales by 3x + 2 so pre_model_hook doesn't cut turns short."""
    from jobsearchagent.agent import JobSearchAgent

    agent = JobSearchAgent(enable_langfuse=False)
    config, _ = agent._build_run_config(active_thread_id="t-1", steps_budget=12)
    assert config["recursion_limit"] == 38


def test_parse_structured_jobs_numbered_and_table_formats():
    """Verify parse_structured_jobs extracts structured cards from numbered Markdown and pipe tables."""
    from jobsearchagent.agent import parse_structured_jobs

    numbered_md = """Here are 2 matching roles:

1. **Junior AI Engineer**
- **Company:** NovaLabs
- **Location:** Remote
- **URL:** https://novalabs.ai/jobs/1
- **Experience:** 0-2 years
- **Match Score:** 78/100
- **Matched Skills:** Python, LangGraph, FastAPI
- **Missing Skills:** Qdrant
- **Reason:** Strong fit for agentic workflows.

2. **RAG Engineer** — Zenith AI (Bengaluru)
- **URL:** https://zenith.io/jobs/rag
- **Match Score:** 64
- **Matched Skills:** Python, RAG
- **Missing Skills:** None
- **Reason:** Matches core RAG stack.
"""
    jobs = parse_structured_jobs(numbered_md)
    assert len(jobs) == 2
    assert jobs[0]["title"] == "Junior AI Engineer"
    assert jobs[0]["company"] == "NovaLabs"
    assert jobs[0]["match_score"] == 78
    assert jobs[0]["matched_skills"] == ["Python", "LangGraph", "FastAPI"]
    assert jobs[0]["missing_skills"] == ["Qdrant"]
    assert jobs[1]["company"] == "Zenith AI"
    assert jobs[1]["location"] == "Bengaluru"
    assert jobs[1]["missing_skills"] == []

    pipe_md = """| # | Job title | Company | Location | URL | Experience required | Match score | Matched skills | Missing skills | Reason |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Junior AI Engineer** | **CaliberFocus** | Chennai | <https://caliberfocus.com/jobs/ai> | 1-3 yr | **58** | Python, Git | Qdrant | Good fundamentals. |"""
    table_jobs = parse_structured_jobs(pipe_md)
    assert len(table_jobs) == 1
    assert table_jobs[0]["title"] == "Junior AI Engineer"
    assert table_jobs[0]["url"] == "https://caliberfocus.com/jobs/ai"
    assert table_jobs[0]["match_score"] == 58


@pytest.mark.asyncio
async def test_arun_recovers_partial_jobs_on_recursion_limit():
    """Verify hitting recursion_limit recovers evaluated jobs from checkpoint instead of blank failure."""
    from types import SimpleNamespace
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    agent = JobSearchAgent(enable_langfuse=False)

    mock_graph = AsyncMock()
    mock_graph.ainvoke.side_effect = RuntimeError("Recursion limit of 38 reached without hitting a stop condition")
    mock_graph.aget_state.return_value = SimpleNamespace(
        values={
            "messages": [
                HumanMessage(content="give me 5 jobs"),
                AIMessage(content="", tool_calls=[{"id": "c1", "name": "firecrawl_scrape", "args": {"url": "https://nova.ai/1"}}]),
                ToolMessage(content="# **Job Specification: Junior AI Engineer**\n- **Company:** NovaAI\n- **URL:** https://nova.ai/1", tool_call_id="c1"),
            ]
        }
    )

    mock_summary_llm = AsyncMock()
    mock_summary_llm.ainvoke.return_value = AIMessage(
        content=(
            "1. **Junior AI Engineer**\n"
            "- **Company:** NovaAI\n"
            "- **Location:** Remote\n"
            "- **URL:** https://nova.ai/1\n"
            "- **Experience:** 0-2 years\n"
            "- **Match Score:** 76/100\n"
            "- **Matched Skills:** Python, LangGraph\n"
            "- **Missing Skills:** None\n"
            "- **Reason:** Matches junior profile."
        )
    )

    agent._graph = mock_graph
    agent._summary_llm = mock_summary_llm

    result = await agent.arun("give me 5 jobs")
    assert result["budget_exceeded"] is True
    assert len(result["jobs"]) == 1
    assert result["jobs"][0]["title"] == "Junior AI Engineer"
    assert result["jobs"][0]["match_score"] == 76
    assert len(result["tool_calls"]) == 1


@pytest.mark.asyncio
async def test_runguard_max_search_calls_cap():
    """Verify RunGuard enforces max_search_calls cleanly without blocking scrapes."""
    assert RunGuard(target_jobs=1).max_search_calls == 4
    assert RunGuard(target_jobs=5).max_search_calls == 6
    assert RunGuard(target_jobs=10).max_search_calls == 8

    search_hits = 0
    scrape_hits = 0

    @tool
    def jobs_search(query: str) -> str:
        """Search jobs."""
        nonlocal search_hits
        search_hits += 1
        return f"Found results for {query}"

    @tool
    def firecrawl_scrape(url: str) -> str:
        """Scrape URL."""
        nonlocal scrape_hits
        scrape_hits += 1
        return f"Scraped {url}"

    guard = RunGuard(target_jobs=5)  # max_search_calls = 6
    guarded_search = guard.wrap_tool(jobs_search)
    guarded_scrape = guard.wrap_tool(firecrawl_scrape)

    for i in range(6):
        res = await guarded_search.ainvoke({"query": f"ai engineer {i}"})
        assert "Found results" in res
    assert search_hits == 6

    blocked = await guarded_search.ainvoke({"query": "ai engineer extra"})
    assert "Search cap reached (6/6" in blocked
    assert search_hits == 6  # underlying tool was NOT called again

    # Scrape tools remain unaffected after search cap is reached
    scraped = await guarded_scrape.ainvoke({"url": "https://example.com/job/1"})
    assert scraped == "Scraped https://example.com/job/1"
    assert scrape_hits == 1


def test_build_system_prompt_includes_all_skills_and_anti_inversion_rules(tmp_path):
    """Verify build_system_prompt does not truncate past 35 skills and warns against inverting missing_skills."""
    import json
    from jobsearchagent.agent import build_system_prompt

    skills = [f"Skill{i}" for i in range(1, 40)]
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "target_roles": ["AI Engineer", "RAG Engineer"],
                "skills": skills,
                "years_experience": 0.7,
                "max_experience_years": 2.0,
                "locations": ["Chennai", "Remote"],
                "include_keywords": ["LangGraph"],
                "exclude_keywords": ["Senior"],
            }
        ),
        encoding="utf-8",
    )

    prompt = build_system_prompt(profile_path=profile_path)
    assert "Skill37" in prompt
    assert "Skill39" in prompt
    assert "0.7 years" in prompt
    assert "Include Keywords: LangGraph" in prompt
    assert "Exclude Keywords: Senior" in prompt
    assert "NEVER list the candidate's own profile skills" in prompt


def test_agent_sanitize_parsed_jobs_strips_candidate_skills(tmp_path):
    """Verify _sanitize_parsed_jobs removes candidate skills and aliases from missing_skills."""
    import json

    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "target_roles": ["AI Engineer", "RAG Engineer"],
                "skills": [
                    "Python",
                    "LangChain",
                    "LangGraph",
                    "FastAPI",
                    "Docker",
                    "AWS",
                    "GitHub Actions",
                    "CI/CD",
                    "Prometheus",
                    "RAGAS",
                ],
            }
        ),
        encoding="utf-8",
    )
    agent = JobSearchAgent(profile_path=profile_path, enable_langfuse=False)
    cleaned = agent._sanitize_parsed_jobs(
        [
            {
                "title": "Junior LLM Engineer",
                "matched_skills": ["LLM", "Python (implied)"],
                "missing_skills": [
                    "LangChain",
                    "LangGraph",
                    "RAG",
                    "FastAPI",
                    "Docker",
                    "AWS",
                    "CI/CD",
                    "Prometheus",
                    "Not specified (job posting does not enumerate required technical skills)",
                    "Kubernetes",
                ],
            }
        ]
    )
    assert cleaned[0]["missing_skills"] == ["Kubernetes"]
    assert "Matches 2 required skill(s)" in cleaned[0]["reason"]


@pytest.mark.asyncio
async def test_arun_target_jobs_overrides_prompt():
    """Verify explicit target_jobs injects override instructions into the agent HumanMessage."""
    from langchain_core.messages import AIMessage

    agent = JobSearchAgent(enable_langfuse=False)
    captured_inputs = {}

    async def fake_ainvoke(inputs, config=None):
        captured_inputs.update(inputs)
        return {"messages": [AIMessage(content="Found 3 matching roles.")]}

    mock_graph = MagicMock()
    mock_graph.ainvoke = fake_ainvoke
    agent._graph = mock_graph

    await agent.arun("Find AI Engineer role in delhi", target_jobs=3)

    sent_msg = captured_inputs["messages"][0].content
    assert "Target Jobs = 3" in sent_msg
    assert "return 3 matching roles" in sent_msg
    assert agent.runguard.requested_jobs == 3


@pytest.mark.asyncio
async def test_runguard_url_state_recovery_and_neutral_skip_handling():
    """Verify RunGuard records scraped/skipped URL state, neutralizes skip text, and recovers missing URLs."""
    from jobsearchagent.agent import parse_structured_jobs

    # Non-http URLs like 'Not specified' must parse to empty string, never relative paths
    parsed = parse_structured_jobs(
        "1. **AI Engineer**\n"
        "- **Company:** NovaLabs\n"
        "- **Location:** Remote\n"
        "- **URL:** Not specified\n"
        "- **Match Score:** 80/100\n"
        "- **Matched Skills:** Python\n"
        "- **Missing Skills:** None\n"
        "- **Reason:** Strong fit."
    )
    assert parsed[0]["url"] == ""

    @tool
    def firecrawl_scrape(url: str) -> str:
        """Scrape job URL."""
        if "expired" in url:
            return (
                "# **Scrape Rejected / Restricted (Skip This URL)**\n"
                f"- **URL:** {url}\n"
                "- **Reason:** Job posting closed on example.com\n"
                "- **Next Step:** Skip."
            )
        return (
            "# **Job Specification: AI Engineer**\n"
            f"- **URL:** {url}\n"
            "- **Company:** NovaLabs\n"
            "- **Location:** Remote\n"
            "- **Experience Required:** 1 year\n"
            "- **Deterministic Match Score (Python Formula):** 80/100"
        )

    guard = RunGuard(target_jobs=1)
    guarded = guard.wrap_tool(firecrawl_scrape)

    skip_res = await guarded.ainvoke({"url": "https://example.com/jobs/expired"})
    assert "dropped" not in skip_res.lower()
    assert "Unavailable URL — skip it" in skip_res
    assert len(guard.skipped_urls_state) == 1
    assert guard.skipped_urls_state[0]["site"] == "example.com"

    ok_res = await guarded.ainvoke({"url": "https://novalabs.ai/jobs/ai-eng"})
    assert "1 valid jobs evaluated. Write your final answer now." in ok_res
    assert "https://novalabs.ai/jobs/ai-eng" in guard.scraped_jobs_state

    # Agent recovers missing URL from RunGuard state and builds shortfall note cleanly
    agent = JobSearchAgent(enable_langfuse=False)
    agent.runguard = guard
    recovered = agent._sanitize_parsed_jobs(parsed)
    assert recovered[0]["url"] == "https://novalabs.ai/jobs/ai-eng"

    guard.requested_jobs = 3
    note = agent._build_shortfall_note(1, budget_exceeded=False)
    assert "Found 1 valid role(s) (requested 3)" in note
    assert "example.com" in note


@pytest.mark.asyncio
async def test_runguard_tier_gate_skips_firecrawl_search_when_tier1_has_5_plus_direct_urls():
    """Verify RunGuard skips Tier 2/3 firecrawl_search once Tier 1 jobs_search yields 5+ direct URLs."""
    web_calls = 0

    @tool
    def jobs_search(query: str) -> str:
        """Tier 1 job search."""
        return "\n".join(
            [f"{i}. AI Engineer\n   URL: https://jobs.workable.com/view/job{i}" for i in range(1, 6)]
        )

    @tool
    def firecrawl_search(query: str) -> str:
        """Tier 2/3 web search."""
        nonlocal web_calls
        web_calls += 1
        return "1. Backup Role\n   URL: https://acme.ai/careers/ai"

    @tool
    def firecrawl_scrape(url: str) -> str:
        """Scrape URL."""
        return (
            "# **Scrape Rejected / Restricted (Skip This URL)**\n"
            f"- **URL:** {url}\n"
            "- **Reason:** Expired\n"
            "- **Next Step:** Skip."
        )

    guard = RunGuard(target_jobs=3)
    g_jobs = guard.wrap_tool(jobs_search)
    g_web = guard.wrap_tool(firecrawl_search)
    g_scrape = guard.wrap_tool(firecrawl_scrape)

    await g_jobs.ainvoke({"query": "AI Engineer"})
    assert guard.unvisited_direct_urls_count() == 5

    # Tier 2/3 search must be blocked while 5 unvisited direct URLs remain
    blocked = await g_web.ainvoke({"query": "AI Engineer careers"})
    assert "Tier 1 already provided 5 direct candidate URLs" in blocked
    assert web_calls == 0

    # Once a direct URL is skipped so unvisited < 5, Tier 2/3 search unlocks
    await g_scrape.ainvoke({"url": "https://jobs.workable.com/view/job1"})
    assert guard.unvisited_direct_urls_count() == 4
    allowed = await g_web.ainvoke({"query": "AI Engineer careers"})
    assert web_calls == 1
    assert "https://acme.ai/careers/ai" in allowed
