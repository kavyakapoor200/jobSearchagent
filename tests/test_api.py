"""FastAPI integration tests for JobSearchAgent backend & static UI serving."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from jobsearchagent.api import AgentRuntimeManager, create_app
from jobsearchagent.csv_tools import CSVJobStore
from jobsearchagent.profile_builder import UserProfile


def test_health_and_spa_serving(monkeypatch, tmp_path):
    """Verify /api/health returns runtime diagnostics and serves built React index.html."""
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>JobSearchAgent UI</body></html>", encoding="utf-8")

    monkeypatch.setenv("JOB_CSV_PATH", str(tmp_path / "jobs.csv"))
    monkeypatch.setenv("JOB_PROFILE_PATH", str(tmp_path / "profile.json"))
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test-123")

    app = create_app(frontend_dist_dir=dist_dir, require_auth=False)
    client = TestClient(app)

    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["firecrawl_transport"] == "streamable_http"
    assert body["profile_exists"] is False

    spa_res = client.get("/")
    assert spa_res.status_code == 200
    assert "JobSearchAgent UI" in spa_res.text


def _realistic_resume_bytes() -> bytes:
    text = "\n".join(
        [
            "Kavya Test",
            "kavya.test@example.com | +91-9876543210 | github.com/kavyatest",
            "",
            "Summary",
            "AI Engineer experienced in building production Python services, FastAPI backends, and agent workflows.",
            "",
            "Technical Skills",
            "Python, FastAPI, Docker, PostgreSQL, pytest, REST APIs, LangGraph",
            "",
            "Work Experience",
            "AI Engineer Intern - Sample Corp (2025 - 2026) | Remote",
            "- Built AI agents using Python and FastAPI for automated candidate screening, structured document parsing, and evaluation.",
            "- Deployed containerized REST services in Docker with automated pytest regression suites, health monitoring, and metrics.",
            "- Integrated PostgreSQL persistence, retry-safe API clients, and token-rate guardrails across multi-step orchestration pipelines.",
            "- Collaborated closely with backend teams to expose tool workflows via FastMCP and standardize error handling.",
            "",
            "Projects",
            "Resume Matcher | Python, FastAPI, LangGraph, Qdrant",
            "- Created deterministic validation and LLM extraction services to match technical resumes against role criteria.",
            "- Reduced false positives by cross-verifying extracted competencies directly against source text lines and headings.",
            "- Implemented REST endpoints, CSV export pipelines, and interactive React dashboard components with unit test coverage.",
            "",
            "Education",
            "B.Tech in Electronics and Communication Engineering (2022 - 2026) - CGPA 8.5",
            "Coursework in algorithms, software design, databases, operating systems, computer networks, and applied machine learning systems.",
        ]
    )
    return text.encode("utf-8")


def test_profile_get_update_delete_and_upload(monkeypatch, tmp_path):
    """Verify reading, updating, deleting, and uploading resumes to profile.json."""
    profile_path = tmp_path / "profile.json"
    monkeypatch.setenv("JOB_PROFILE_PATH", str(profile_path))

    app = create_app(frontend_dist_dir=tmp_path / "missing_dist", require_auth=False)
    client = TestClient(app)

    # Initial empty state
    res0 = client.get("/api/profile")
    assert res0.status_code == 200
    assert res0.json()["exists"] is False

    # Update profile preferences
    put_res = client.put(
        "/api/profile",
        json={
            "target_roles": ["AI Engineer", "RAG Engineer"],
            "skills": ["Python", "LangGraph"],
            "years_experience": 1.5,
            "max_experience_years": 3.0,
            "locations": ["Bengaluru", "Remote"],
            "include_keywords": ["LLM"],
            "exclude_keywords": ["Senior Director"],
        },
    )
    assert put_res.status_code == 200
    assert put_res.json()["profile"]["target_roles"] == ["AI Engineer", "RAG Engineer"]
    assert profile_path.exists()

    # Upload resume text file (mock LLM extractor)
    monkeypatch.setattr(
        "jobsearchagent.api.extract_profile_with_llm",
        lambda _text: UserProfile(
            target_roles=["AI Engineer"],
            skills=["Python", "FastAPI", "HallucinatedSkill"],
            years_experience=2.0,
            max_experience_years=3.0,
            locations=["Remote"],
        ),
    )
    upload_res = client.post(
        "/api/profile/upload",
        files={"file": ("resume.txt", _realistic_resume_bytes(), "text/plain")},
    )
    assert upload_res.status_code == 200
    data = upload_res.json()
    assert data["profile"]["skills"] == ["Python", "FastAPI"]
    assert data["rejected_unverified_skills"] == ["HallucinatedSkill"]
    assert data["validation"]["is_valid"] is True

    # Delete profile removes profile.json cleanly
    del_res = client.delete("/api/profile")
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "deleted"
    assert del_res.json()["exists"] is False
    assert not profile_path.exists()


def test_profile_upload_rejects_non_resume_without_overwriting(monkeypatch, tmp_path):
    """Non-resume gibberish must be rejected (400) before LLM call without wiping existing profile.json."""
    profile_path = tmp_path / "profile.json"
    existing_profile = UserProfile(target_roles=["AI Engineer"], skills=["Python"], locations=["Remote"])
    profile_path.write_text(existing_profile.model_dump_json(), encoding="utf-8")
    monkeypatch.setenv("JOB_PROFILE_PATH", str(profile_path))

    llm_called = False

    def fail_if_called(_text):
        nonlocal llm_called
        llm_called = True
        return existing_profile

    monkeypatch.setattr("jobsearchagent.api.extract_profile_with_llm", fail_if_called)

    app = create_app(frontend_dist_dir=tmp_path / "missing_dist", require_auth=False)
    client = TestClient(app)

    bad_res = client.post(
        "/api/profile/upload",
        files={"file": ("random.txt", b"atrangi random text hello world recipe 123", "text/plain")},
    )
    assert bad_res.status_code == 400
    assert llm_called is False
    assert json.loads(profile_path.read_text(encoding="utf-8"))["skills"] == ["Python"]


def test_agent_run_requires_uploaded_profile(monkeypatch, tmp_path):
    """Running the agent without an existing profile.json returns 400 'Upload your resume first.'."""
    monkeypatch.setenv("JOB_PROFILE_PATH", str(tmp_path / "missing_profile.json"))
    app = create_app(frontend_dist_dir=tmp_path / "missing_dist", require_auth=False)
    client = TestClient(app)

    res = client.post("/api/agent/run", json={"question": "Find AI jobs"})
    assert res.status_code == 400
    assert "Upload your resume first" in res.json()["detail"]


def test_jobs_list_and_export(monkeypatch, tmp_path):
    """Verify /api/jobs lists CSV rows newest-first and /api/jobs/export returns CSV."""
    csv_path = tmp_path / "jobs.csv"
    monkeypatch.setenv("JOB_CSV_PATH", str(csv_path))

    store = CSVJobStore(csv_path=csv_path)
    store.save_job(
        url="https://example.com/job-1",
        title="Junior AI Engineer",
        company="Acme AI",
        location="Bengaluru",
        match_score=82,
        matched_skills=["Python", "LangGraph"],
        missing_skills=["Kubernetes"],
        reason="Strong fit",
    )

    app = create_app(frontend_dist_dir=tmp_path / "missing_dist", require_auth=False)
    client = TestClient(app)

    res = client.get("/api/jobs")
    assert res.status_code == 200
    payload = res.json()
    assert payload["total"] == 1
    assert payload["average_score"] == 82.0
    assert payload["jobs"][0]["title"] == "Junior AI Engineer"

    exp = client.get("/api/jobs/export")
    assert exp.status_code == 200
    assert "Junior AI Engineer" in exp.text


def test_agent_run_and_hitl_resume(monkeypatch, tmp_path):
    """Verify /api/agent/run pauses on HITL interrupt and /api/agent/resume continues the thread."""
    import asyncio

    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        UserProfile(target_roles=["AI Engineer"], skills=["Python"], locations=["Remote"]).model_dump_json(),
        encoding="utf-8",
    )
    monkeypatch.setenv("JOB_PROFILE_PATH", str(profile_path))

    mock_agent = AsyncMock()
    mock_agent.arun.return_value = {
        "answer": "Paused awaiting approval.",
        "tool_calls": [],
        "thread_id": "thread-hitl-1",
        "trace_id": "trace-abc",
        "trace_url": "https://cloud.langfuse.com/trace/trace-abc",
        "interrupted": True,
        "interrupt_data": {"action": "save_job_to_csv", "prompt": "Approve save?"},
        "guardrail": {"target_jobs": 1, "requested_jobs": 1, "max_steps": 8, "dedup_hits": 0, "tpm_cooldowns": 0},
    }
    mock_agent.aresume.return_value = {
        "answer": "Job saved successfully.",
        "tool_calls": [{"tool": "save_job_to_csv", "args": {"title": "AI Engineer"}, "id": "tc-1"}],
        "thread_id": "thread-hitl-1",
        "trace_id": "trace-abc",
        "trace_url": "https://cloud.langfuse.com/trace/trace-abc",
        "interrupted": False,
        "interrupt_data": None,
        "guardrail": {"target_jobs": 1, "requested_jobs": 1, "max_steps": 8, "dedup_hits": 0, "tpm_cooldowns": 0},
    }

    manager = AgentRuntimeManager(csv_path=tmp_path / "jobs.csv", checkpoint_path=tmp_path / "checkpoints.db")
    mock_agent.aclose = AsyncMock()
    manager._agents[(True, True)] = mock_agent
    manager._locks[(True, True)] = asyncio.Lock()

    app = create_app(frontend_dist_dir=tmp_path / "missing_dist", runtime_manager=manager, require_auth=False)
    client = TestClient(app)

    run_res = client.post(
        "/api/agent/run",
        json={"question": "Find AI jobs", "require_save_approval": True},
    )
    assert run_res.status_code == 200
    assert run_res.json()["interrupted"] is True
    assert run_res.json()["thread_id"] == "thread-hitl-1"

    resume_res = client.post(
        "/api/agent/resume",
        json={"thread_id": "thread-hitl-1", "approved": True},
    )
    assert resume_res.status_code == 200
    assert resume_res.json()["interrupted"] is False
    assert "Job saved successfully." in resume_res.json()["answer"]


def test_profile_update_invalidates_cached_agents_and_uses_env_path(monkeypatch, tmp_path):
    """Verify profile writes invalidate cached agents and load_user_profile honors JOB_PROFILE_PATH."""
    import asyncio
    from jobsearchagent.agent import load_user_profile

    profile_path = tmp_path / "custom_profile.json"
    monkeypatch.setenv("JOB_PROFILE_PATH", str(profile_path))

    manager = AgentRuntimeManager(csv_path=tmp_path / "jobs.csv", checkpoint_path=tmp_path / "checkpoints.db")
    fake_agent = AsyncMock()
    fake_agent.aclose = AsyncMock()
    manager._agents[(False, True)] = fake_agent
    manager._locks[(False, True)] = asyncio.Lock()

    app = create_app(frontend_dist_dir=tmp_path / "missing_dist", runtime_manager=manager, require_auth=False)
    client = TestClient(app)

    put_res = client.put(
        "/api/profile",
        json={
            "target_roles": ["MLOps Engineer"],
            "skills": ["Docker", "AWS", "Python"],
            "years_experience": 2.0,
            "max_experience_years": 4.0,
            "locations": ["Remote"],
            "include_keywords": [],
            "exclude_keywords": [],
        },
    )
    assert put_res.status_code == 200
    assert len(manager._agents) == 0

    loaded = load_user_profile()
    assert loaded["target_roles"] == ["MLOps Engineer"]
    assert loaded["max_experience_years"] == 4.0


@pytest.mark.asyncio
async def test_sqlite_hitl_persists_across_manager_restart(tmp_path):
    """Verify paused LangGraph HITL state in SQLite survives a full manager/server restart."""
    import aiosqlite
    from langchain_core.tools import tool
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command
    from typing_extensions import TypedDict
    from jobsearchagent.agent import RunGuard
    from jobsearchagent.api import AgentRuntimeManager

    ckpt_path = tmp_path / "checkpoints.db"
    saved = []

    @tool
    def save_job_to_csv(title: str, company: str) -> str:
        """Save job to CSV."""
        saved.append({"title": title, "company": company})
        return f"Saved {title} at {company}"

    guard = RunGuard(require_save_approval=True)
    guarded_save = guard.wrap_tool(save_job_to_csv)

    class S(TypedDict):
        result: str

    async def node(_state: S):
        return {"result": await guarded_save.ainvoke({"title": "AI Eng", "company": "Plansom"})}

    def build_graph(saver):
        b = StateGraph(S)
        b.add_node("save_node", node)
        b.add_edge(START, "save_node")
        b.add_edge("save_node", END)
        return b.compile(checkpointer=saver)

    # Boot 1: Pause on HITL interrupt and persist to SQLite
    async with aiosqlite.connect(str(ckpt_path)) as conn1:
        saver1 = AsyncSqliteSaver(conn1)
        await saver1.setup()
        g1 = build_graph(saver1)
        out1 = await g1.ainvoke({}, config={"configurable": {"thread_id": "persist-thread-1"}})
        assert "__interrupt__" in out1
        assert len(saved) == 0

    mgr1 = AgentRuntimeManager(csv_path=tmp_path / "jobs.csv", checkpoint_path=ckpt_path)
    mgr1._save_thread_metadata(
        thread_id="persist-thread-1",
        require_save_approval=True,
        include_csv_tools=True,
        requested_jobs=1,
    )

    # Boot 2: Fresh manager & fresh SQLite connection (simulating container redeploy)
    mgr2 = AgentRuntimeManager(csv_path=tmp_path / "jobs.csv", checkpoint_path=ckpt_path)
    meta = mgr2._load_thread_metadata("persist-thread-1")
    assert meta is not None
    assert meta["require_save_approval"] is True
    assert meta["include_csv_tools"] is True
    assert meta["requested_jobs"] == 1

    async with aiosqlite.connect(str(ckpt_path)) as conn2:
        saver2 = AsyncSqliteSaver(conn2)
        await saver2.setup()
        ckpt = await saver2.aget_tuple({"configurable": {"thread_id": "persist-thread-1"}})
        assert ckpt is not None
        g2 = build_graph(saver2)
        out2 = await g2.ainvoke(
            Command(resume={"approved": True}),
            config={"configurable": {"thread_id": "persist-thread-1"}},
        )
        assert len(saved) == 1
        assert "Saved AI Eng at Plansom" in out2["result"]


def test_manual_save_job_endpoint_and_duplicate_skip(monkeypatch, tmp_path):
    """Verify POST /api/jobs saves user-selected jobs (even < 60%) and skips duplicates."""
    csv_path = tmp_path / "manual_jobs.csv"
    monkeypatch.setenv("JOB_CSV_PATH", str(csv_path))

    app = create_app(frontend_dist_dir=tmp_path / "missing_dist", require_auth=False)
    client = TestClient(app)

    payload = {
        "url": "https://caliberfocus.com/jobs/ai-engineer",
        "title": "Junior AI Engineer",
        "company": "CaliberFocus",
        "location": "Chennai",
        "match_score": 58,
        "matched_skills": ["Python", "Docker", "AWS"],
        "missing_skills": ["ChromaDB"],
        "reason": "Strong core Python and cloud fundamentals.",
    }

    res1 = client.post("/api/jobs", json=payload)
    assert res1.status_code == 200
    assert res1.json()["status"] == "saved"

    res_list = client.get("/api/jobs")
    assert res_list.status_code == 200
    assert res_list.json()["total"] == 1
    assert res_list.json()["jobs"][0]["title"] == "Junior AI Engineer"

    res2 = client.post("/api/jobs", json=payload)
    assert res2.status_code == 200
    assert res2.json()["status"] == "skipped"


def test_auto_save_persists_qualifying_jobs_without_llm_tool_calls(monkeypatch, tmp_path):
    """Verify auto_save saves >= 60% parsed jobs directly in Python while skipping < 60%."""
    import asyncio
    from jobsearchagent.profile_builder import UserProfile

    csv_path = tmp_path / "auto_jobs.csv"
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        UserProfile(target_roles=["AI Engineer"], skills=["Python"], locations=["Remote"]).model_dump_json(),
        encoding="utf-8",
    )
    monkeypatch.setenv("JOB_CSV_PATH", str(csv_path))
    monkeypatch.setenv("JOB_PROFILE_PATH", str(profile_path))

    mock_agent = AsyncMock()
    mock_agent.aclose = AsyncMock()
    mock_agent.arun.return_value = {
        "answer": "Evaluated 2 jobs.",
        "jobs": [
            {
                "url": "https://example.com/good-role",
                "title": "Junior AI Engineer",
                "company": "Acme AI",
                "location": "Remote",
                "match_score": 74,
                "matched_skills": ["Python"],
                "missing_skills": [],
                "reason": "Great match.",
            },
            {
                "url": "https://example.com/weak-role",
                "title": "Senior Architect",
                "company": "BigCo",
                "location": "Remote",
                "match_score": 45,
                "matched_skills": [],
                "missing_skills": ["Java"],
                "reason": "Too senior.",
            },
        ],
        "tool_calls": [],
        "thread_id": "thread-auto-1",
        "interrupted": False,
    }

    manager = AgentRuntimeManager(csv_path=csv_path, checkpoint_path=tmp_path / "checkpoints.db")
    manager._agents[(False, True)] = mock_agent
    manager._locks[(False, True)] = asyncio.Lock()

    app = create_app(frontend_dist_dir=tmp_path / "missing_dist", runtime_manager=manager, require_auth=False)
    client = TestClient(app)

    res = client.post(
        "/api/agent/run",
        json={"question": "give me 5 jobs", "auto_save": True, "require_save_approval": False},
    )
    assert res.status_code == 200
    assert res.json()["auto_saved_count"] == 1

    saved = client.get("/api/jobs").json()
    assert saved["total"] == 1
    assert saved["jobs"][0]["url"] == "https://example.com/good-role"


def test_auto_save_skips_aggregator_urls_and_sanitizes_missing_skills(monkeypatch, tmp_path):
    """Verify aggregator search URLs are never auto-saved and candidate skills are stripped from missing_skills."""
    import asyncio
    from jobsearchagent.profile_builder import UserProfile

    csv_path = tmp_path / "filtered_jobs.csv"
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        UserProfile(
            target_roles=["AI Engineer", "RAG Engineer"],
            skills=["Python", "LangChain", "LangGraph", "FastAPI", "Docker", "AWS", "CI/CD", "Prometheus", "RAGAS"],
            locations=["Chennai", "Remote"],
        ).model_dump_json(),
        encoding="utf-8",
    )
    monkeypatch.setenv("JOB_CSV_PATH", str(csv_path))
    monkeypatch.setenv("JOB_PROFILE_PATH", str(profile_path))

    # Pre-seed an existing CSV row with inverted missing_skills to test GET /api/jobs sanitization too
    seed_store = CSVJobStore(csv_path=csv_path)
    seed_store.save_job(
        url="https://applyx.in/jobs/10719",
        title="Junior AI Engineer",
        company="Luxoft",
        location="Chennai",
        match_score=70,
        matched_skills=["AI"],
        missing_skills=["LangChain", "Docker", "Kubernetes"],
        reason="Existing row",
    )

    mock_agent = AsyncMock()
    mock_agent.aclose = AsyncMock()
    mock_agent.arun.return_value = {
        "answer": "Evaluated 3 items.",
        "jobs": [
            {
                "url": "https://www.ziprecruiter.com/Jobs/Llm-Engineer-Junior",
                "title": "Junior LLM Engineer (Remote)",
                "company": "ZipRecruiter",
                "location": "Remote",
                "match_score": 72,
                "matched_skills": ["LLM", "Python"],
                "missing_skills": ["LangChain", "Docker"],
                "reason": "Aggregator page.",
            },
            {
                "url": "https://uk.indeed.com/q-junior-llm-engineer-l-remote-jobs.html",
                "title": "Junior LLM Engineer (Remote)",
                "company": "Indeed",
                "location": "Remote",
                "match_score": 78,
                "matched_skills": ["LLM"],
                "missing_skills": ["FastAPI", "AWS"],
                "reason": "Search page.",
            },
            {
                "url": "https://in.linkedin.com/jobs/view/junior-ai-engineer-at-caliberfocus-inc-4319431648",
                "title": "Junior AI Engineer",
                "company": "CaliberFocus, Inc.",
                "location": "Chennai",
                "match_score": 75,
                "matched_skills": ["AI"],
                "missing_skills": ["LangChain", "LangGraph", "RAG", "FastAPI", "Docker", "AWS", "CI/CD", "Prometheus", "Rust"],
                "reason": "Direct LinkedIn posting.",
            },
        ],
        "tool_calls": [],
        "thread_id": "thread-auto-2",
        "interrupted": False,
    }

    manager = AgentRuntimeManager(csv_path=csv_path, checkpoint_path=tmp_path / "checkpoints.db")
    manager._agents[(False, True)] = mock_agent
    manager._locks[(False, True)] = asyncio.Lock()

    app = create_app(frontend_dist_dir=tmp_path / "missing_dist", runtime_manager=manager, require_auth=False)
    client = TestClient(app)

    res = client.post(
        "/api/agent/run",
        json={"question": "give me 5 jobs", "auto_save": True, "require_save_approval": False},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["auto_saved_count"] == 1
    assert body["jobs"][2]["missing_skills"] == ["Rust"]

    saved = client.get("/api/jobs").json()
    assert saved["total"] == 2
    urls = [j["url"] for j in saved["jobs"]]
    assert "https://www.ziprecruiter.com/Jobs/Llm-Engineer-Junior" not in urls
    assert "https://uk.indeed.com/q-junior-llm-engineer-l-remote-jobs.html" not in urls
    assert saved["jobs"][0]["missing_skills"] == "Rust"
    assert saved["jobs"][1]["missing_skills"] == "Kubernetes"


def test_delete_saved_job_endpoint(monkeypatch, tmp_path):
    """Verify DELETE /api/jobs removes the specified job URL from jobs.csv and returns 404 when absent."""
    csv_path = tmp_path / "delete_jobs.csv"
    monkeypatch.setenv("JOB_CSV_PATH", str(csv_path))

    store = CSVJobStore(csv_path=csv_path)
    store.save_job(
        url="https://uk.indeed.com/q-junior-llm-engineer-l-remote-jobs.html",
        title="Junior LLM Engineer",
        company="Indeed",
        location="Remote",
        match_score=78,
        matched_skills=["LLM"],
        missing_skills=[],
        reason="Old row",
    )
    store.save_job(
        url="https://applyx.in/jobs/10719",
        title="Junior AI Engineer",
        company="Luxoft",
        location="Chennai",
        match_score=70,
        matched_skills=["AI"],
        missing_skills=[],
        reason="Keep row",
    )

    app = create_app(frontend_dist_dir=tmp_path / "missing_dist", require_auth=False)
    client = TestClient(app)

    del_res = client.delete(
        "/api/jobs",
        params={"url": "https://uk.indeed.com/q-junior-llm-engineer-l-remote-jobs.html"},
    )
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "deleted"
    assert del_res.json()["remaining"] == 1

    listed = client.get("/api/jobs").json()
    assert listed["total"] == 1
    assert listed["jobs"][0]["url"] == "https://applyx.in/jobs/10719"

    missing_res = client.delete("/api/jobs", params={"url": "https://example.com/nonexistent"})
    assert missing_res.status_code == 404
