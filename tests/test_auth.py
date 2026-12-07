"""Authentication, ephemeral guest 1-run trial, workspace isolation, and LRU agent eviction tests."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from jobsearchagent.api import AgentRuntimeManager, create_app
from jobsearchagent.auth import AuthStore, SESSION_COOKIE_NAME, hash_password, verify_password
from jobsearchagent.profile_builder import UserProfile


def _valid_resume_bytes() -> bytes:
    return "\n".join(
        [
            "Riya Sharma",
            "riya.sharma@example.com | +91-9876543210 | linkedin.com/in/riyasharma",
            "",
            "Summary",
            "AI Engineer experienced in Python, FastAPI, LangGraph agents, MCP integrations, and RAG pipelines.",
            "",
            "Technical Skills",
            "Python, FastAPI, LangGraph, Docker, Qdrant, PostgreSQL, Git, pytest",
            "",
            "Work Experience",
            "AI Engineering Intern - TechLabs (2025 - 2026) | Remote",
            "- Built autonomous LangGraph agents with tool deduplication, token rate pacing, and SQLite checkpoints across multi-step runs.",
            "- Deployed containerized FastAPI and React web applications on AWS EC2 with Caddy HTTPS, EBS storage, and automated test suites.",
            "- Integrated Qdrant vector search, semantic reranking, and structured job description extraction pipelines for high-precision retrieval.",
            "- Instrumented Langfuse OpenTelemetry tracing spans and automated runtime evaluation scores across production workflows.",
            "",
            "Projects",
            "Job Search Assistant | Python, FastAPI, MCP, React, Docker",
            "- Created deterministic resume validation checks and guarded CSV persistence with threshold enforcement and duplicate protection.",
            "- Added Langfuse OpenTelemetry tracing, multi-user authentication, and human-in-the-loop pause and resume approval workflows.",
            "- Configured GitHub Actions CI/CD pipelines pushing container images to Amazon ECR with zero-SSH SSM deployment.",
            "",
            "Education",
            "B.Tech in Computer Science and Engineering (2022 - 2026) - CGPA 8.6 | India",
            "Relevant coursework in algorithms, machine learning, databases, distributed systems, software engineering, and natural language processing.",
        ]
    ).encode("utf-8")


def _make_store(tmp_path: Path) -> AuthStore:
    return AuthStore(
        db_path=tmp_path / "state" / "auth.db",
        state_root=tmp_path / "state",
        guest_root=tmp_path / "tmp_guests",
        secret_key="unit-test-secret-key",
    )


def test_auth_password_hashing_and_cookie_tampering(tmp_path):
    """Verify scrypt password hashing and HMAC-signed session cookie tamper rejection."""
    pw_hash = hash_password("supersecret123")
    assert verify_password("supersecret123", pw_hash) is True
    assert verify_password("wrong-pass", pw_hash) is False

    store = _make_store(tmp_path)
    token = store.issue_token(mode="user", subject_id="usr-abc", max_age_seconds=3600)
    assert store.verify_token(token)["id"] == "usr-abc"

    # Tamper payload -> rejected
    body, sig = token.split(".", 1)
    tampered = f"{body[:-1]}X.{sig}"
    assert store.verify_token(tampered) is None

    # Expired token -> rejected
    expired = store.issue_token(mode="user", subject_id="usr-abc", max_age_seconds=-5)
    assert store.verify_token(expired) is None


def test_auth_register_login_and_user_isolation(monkeypatch, tmp_path):
    """Registered users get HttpOnly cookies and completely isolated persistent EBS workspaces."""
    store = _make_store(tmp_path)
    manager = AgentRuntimeManager(
        csv_path=tmp_path / "state" / "jobs.csv",
        checkpoint_path=tmp_path / "state" / "checkpoints.db",
    )
    app = create_app(
        frontend_dist_dir=tmp_path / "missing_dist",
        runtime_manager=manager,
        auth_store=store,
        require_auth=True,
    )

    # Unauthenticated access is blocked on protected routes (while /api/health & /api/auth/me remain readable)
    anon = TestClient(app)
    assert anon.get("/api/health").status_code == 200
    assert anon.get("/api/auth/me").json()["authenticated"] is False
    assert anon.get("/api/profile").status_code == 401

    monkeypatch.setattr(
        "jobsearchagent.api.extract_profile_with_llm",
        lambda _text: UserProfile(
            target_roles=["AI Engineer"],
            skills=["Python", "FastAPI", "LangGraph"],
            years_experience=1.0,
            max_experience_years=3.0,
            locations=["Remote"],
        ),
    )

    # User A registers & uploads resume
    client_a = TestClient(app)
    reg_a = client_a.post(
        "/api/auth/register",
        json={"email": "alice@example.com", "name": "Alice", "password": "password123"},
    )
    assert reg_a.status_code == 200
    assert reg_a.json()["mode"] == "user"
    assert SESSION_COOKIE_NAME in reg_a.cookies
    assert "HttpOnly" in reg_a.headers.get("set-cookie", "")

    up_a = client_a.post(
        "/api/profile/upload",
        files={"file": ("alice.txt", _valid_resume_bytes(), "text/plain")},
    )
    assert up_a.status_code == 200
    assert client_a.get("/api/profile").json()["exists"] is True

    # User B registers -> gets fresh workspace without seeing Alice's profile
    client_b = TestClient(app)
    reg_b = client_b.post(
        "/api/auth/register",
        json={"email": "bob@example.com", "name": "Bob", "password": "password123"},
    )
    assert reg_b.status_code == 200
    prof_b = client_b.get("/api/profile")
    assert prof_b.status_code == 200
    assert prof_b.json()["exists"] is False

    # Logout clears cookie; login restores Alice's persistent workspace
    assert client_a.post("/api/auth/logout").status_code == 200
    assert client_a.get("/api/profile").status_code == 401

    login_a = client_a.post(
        "/api/auth/login",
        json={"email": "alice@example.com", "password": "password123"},
    )
    assert login_a.status_code == 200
    assert client_a.get("/api/profile").json()["exists"] is True


def test_auth_guest_single_demo_run_allows_hitl_resume_then_locks(monkeypatch, tmp_path):
    """Guest uses ephemeral /tmp storage, completes 1 full demo including HITL resume, then blocks 2nd run."""
    store = _make_store(tmp_path)
    manager = AgentRuntimeManager(
        csv_path=tmp_path / "state" / "jobs.csv",
        checkpoint_path=tmp_path / "state" / "checkpoints.db",
    )

    mock_agent = AsyncMock()
    mock_agent.require_save_approval = True
    mock_agent.include_csv_tools = True
    mock_agent.runguard = AsyncMock()
    mock_agent.runguard.requested_jobs = 1
    mock_agent.profile_path = None
    mock_agent.csv_path = None
    mock_agent.aclose = AsyncMock()
    mock_agent.arun.return_value = {
        "answer": "Paused awaiting save approval.",
        "tool_calls": [],
        "thread_id": "guest-hitl-1",
        "interrupted": True,
        "interrupt_data": {"action": "save_job_to_csv", "prompt": "Approve saving job?"},
    }
    mock_agent.aresume.return_value = {
        "answer": "Saved qualifying AI Engineer job.",
        "tool_calls": [{"tool": "save_job_to_csv", "args": {"title": "AI Engineer"}, "id": "tc-1"}],
        "thread_id": "guest-hitl-1",
        "interrupted": False,
        "interrupt_data": None,
    }

    async def fake_get_agent(**kwargs):
        ws_key = kwargs["workspace_key"]
        lock = asyncio.Lock()
        mock_agent.profile_path = kwargs.get("profile_path")
        mock_agent.csv_path = kwargs.get("csv_path")
        manager._agents[(ws_key, True, True)] = mock_agent
        manager._locks[(ws_key, True, True)] = lock
        return mock_agent, lock

    monkeypatch.setattr(manager, "get_agent", fake_get_agent)
    monkeypatch.setattr(
        "jobsearchagent.api.extract_profile_with_llm",
        lambda _text: UserProfile(
            target_roles=["AI Engineer"],
            skills=["Python", "FastAPI"],
            years_experience=1.0,
            max_experience_years=3.0,
            locations=["Remote"],
        ),
    )

    app = create_app(
        frontend_dist_dir=tmp_path / "missing_dist",
        runtime_manager=manager,
        auth_store=store,
        require_auth=True,
    )
    guest_client = TestClient(app)

    g_start = guest_client.post("/api/auth/guest")
    assert g_start.status_code == 200
    assert g_start.json()["mode"] == "guest"
    assert g_start.json()["guest"]["runs_used"] == 0

    # Must upload resume before running (and failed guard must NOT burn guest run)
    no_prof = guest_client.post("/api/agent/run", json={"question": "Find AI jobs"})
    assert no_prof.status_code == 400
    assert "Upload your resume first" in no_prof.json()["detail"]
    assert guest_client.get("/api/auth/me").json()["guest"]["runs_used"] == 0

    # Upload resume -> saved under ephemeral tmp_guests, NOT EBS state/users
    up = guest_client.post(
        "/api/profile/upload",
        files={"file": ("guest_cv.txt", _valid_resume_bytes(), "text/plain")},
    )
    assert up.status_code == 200
    assert not (tmp_path / "state" / "users").exists()
    assert any((tmp_path / "tmp_guests").rglob("profile.json"))

    # 1st query -> HITL pause (runs_used=1, has_active_hitl=True)
    run1 = guest_client.post(
        "/api/agent/run",
        json={"question": "Find AI jobs", "require_save_approval": True},
    )
    assert run1.status_code == 200
    assert run1.json()["interrupted"] is True
    assert run1.json()["guest"]["has_active_hitl"] is True

    # Guest can Approve & Resume without getting stuck mid-demo!
    resumed = guest_client.post(
        "/api/agent/resume",
        json={"thread_id": "guest-hitl-1", "approved": True},
    )
    assert resumed.status_code == 200
    assert resumed.json()["interrupted"] is False
    assert resumed.json()["guest"]["has_active_hitl"] is False

    # 2nd new query -> blocked with 403 prompt to sign up / sign in
    run2 = guest_client.post("/api/agent/run", json={"question": "Search more jobs"})
    assert run2.status_code == 403
    assert "Guest demo run completed" in run2.json()["detail"]


def test_auth_cross_user_thread_resume_is_blocked(monkeypatch, tmp_path):
    """User B cannot resume a paused HITL thread belonging to User A."""
    store = _make_store(tmp_path)
    manager = AgentRuntimeManager(
        csv_path=tmp_path / "state" / "jobs.csv",
        checkpoint_path=tmp_path / "state" / "checkpoints.db",
    )
    mock_agent = AsyncMock()
    mock_agent.require_save_approval = True
    mock_agent.include_csv_tools = True
    mock_agent.runguard = AsyncMock()
    mock_agent.runguard.requested_jobs = 1
    mock_agent.profile_path = None
    mock_agent.csv_path = None
    mock_agent.aclose = AsyncMock()
    mock_agent.arun.return_value = {"answer": "Paused", "tool_calls": [], "thread_id": "alice-thread", "interrupted": True}

    async def fake_get_agent(**kwargs):
        lock = asyncio.Lock()
        manager._agents[(kwargs["workspace_key"], True, True)] = mock_agent
        manager._locks[(kwargs["workspace_key"], True, True)] = lock
        return mock_agent, lock

    monkeypatch.setattr(manager, "get_agent", fake_get_agent)
    monkeypatch.setattr(
        "jobsearchagent.api.extract_profile_with_llm",
        lambda _text: UserProfile(target_roles=["AI Engineer"], skills=["Python"], locations=["Remote"]),
    )

    app = create_app(runtime_manager=manager, auth_store=store, require_auth=True, frontend_dist_dir=tmp_path / "missing_dist")
    alice = TestClient(app)
    bob = TestClient(app)
    alice.post("/api/auth/register", json={"email": "a@example.com", "name": "A", "password": "password123"})
    bob.post("/api/auth/register", json={"email": "b@example.com", "name": "B", "password": "password123"})

    alice.post("/api/profile/upload", files={"file": ("a.txt", _valid_resume_bytes(), "text/plain")})
    run_res = alice.post("/api/agent/run", json={"question": "Find AI jobs", "require_save_approval": True})
    assert run_res.status_code == 200

    # Bob tries to resume Alice's thread -> blocked (404)
    hijack = bob.post("/api/agent/resume", json={"thread_id": "alice-thread", "approved": True})
    assert hijack.status_code == 404


@pytest.mark.asyncio
async def test_auth_lru_agent_cache_eviction_skips_busy_agent(monkeypatch, tmp_path):
    """LRU cache caps in-memory agents at max_cached_agents and never evicts a locked running agent."""
    manager = AgentRuntimeManager(
        csv_path=tmp_path / "jobs.csv",
        checkpoint_path=tmp_path / "checkpoints.db",
        max_cached_agents=2,
    )
    created = []

    class FakeAgent:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.closed = False
            created.append(self)

        async def initialize(self):
            return None

        async def aclose(self):
            self.closed = True

    monkeypatch.setattr("jobsearchagent.api.JobSearchAgent", FakeAgent)

    a1, lock1 = await manager.get_agent(workspace_key="user:1")
    a2, _lock2 = await manager.get_agent(workspace_key="user:2")
    assert len(manager._agents) == 2

    # Keep user:1 busy while user:3 arrives -> user:2 (idle) is evicted instead of busy user:1!
    async with lock1:
        a3, _lock3 = await manager.get_agent(workspace_key="user:3")
        assert a1.closed is False
        assert a2.closed is True
        assert a3.closed is False
        assert len(manager._agents) == 2

    # Now user:1 is idle; user:4 evicts oldest idle (user:1)
    a4, _lock4 = await manager.get_agent(workspace_key="user:4")
    assert a1.closed is True
    assert a4.closed is False
    assert len(manager._agents) == 2
