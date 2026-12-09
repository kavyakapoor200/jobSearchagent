"""FastAPI Backend Server for JobSearchAgent.

Provides REST endpoints for:
- Running and resuming the LangGraph JobSearchAgent with native HITL (`thread_id` state)
- Reading and exporting saved jobs (`jobs.csv`)
- Managing candidate profile (`profile.json`) and uploading PDF/text resumes
- Serving the built React frontend (`frontend/dist`) in single-container / AWS deployments
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import tempfile
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from jobsearchagent.agent import PROFILE_PATH, JobSearchAgent, load_user_profile
from jobsearchagent.auth import (
    GUEST_COOKIE_MAX_AGE,
    SESSION_COOKIE_NAME,
    USER_COOKIE_MAX_AGE,
    AuthStore,
    WorkspaceContext,
)
from jobsearchagent.csv_tools import (
    CSVJobStore,
    DEFAULT_CSV_PATH,
    SAVE_THRESHOLD,
    filter_missing_skills,
)
from jobsearchagent.observability import is_langfuse_configured
from jobsearchagent.profile_builder import (
    UserProfile,
    extract_profile_with_llm,
    extract_text_from_file,
    pdf_has_embedded_images,
    validate_resume_text,
    verify_skills_in_resume,
)

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=ENV_PATH)
load_dotenv()

logger = logging.getLogger("jobsearchagent.api")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
DEFAULT_CHECKPOINT_PATH = Path("data") / "checkpoints.db"


class RegisterRequest(BaseModel):
    """Request body for user account registration."""

    email: str = Field(..., min_length=3)
    name: str = Field(default="", max_length=80)
    password: str = Field(..., min_length=6)


class LoginRequest(BaseModel):
    """Request body for user login."""

    email: str = Field(..., min_length=3)
    password: str = Field(..., min_length=1)


class AgentRunRequest(BaseModel):
    """Request body for executing a JobSearchAgent query."""

    question: str = Field(..., min_length=1, description="User job search or evaluation prompt")
    target_jobs: Optional[int] = Field(default=None, ge=1, le=100)
    max_steps: Optional[int] = Field(default=None, ge=1, le=60)
    require_save_approval: bool = Field(
        default=False,
        description="Pause via LangGraph HITL interrupt before saving each job to CSV",
    )
    include_csv_tools: bool = Field(default=True)
    auto_save: bool = Field(
        default=False,
        description="Automatically instruct the agent to save evaluated roles with match_score >= 60",
    )
    thread_id: Optional[str] = Field(default=None)


class SaveJobRequest(BaseModel):
    """Request body for manually saving a job row to the user's CSV shortlist."""

    url: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    company: str = Field(default="Unknown")
    location: str = Field(default="Remote")
    posted_date: str = Field(default="")
    match_score: int = Field(default=0, ge=0, le=100)
    matched_skills: List[str] | str = Field(default_factory=list)
    missing_skills: List[str] | str = Field(default_factory=list)
    reason: str = Field(default="")


class AgentResumeRequest(BaseModel):
    """Request body for resuming an interrupted LangGraph HITL thread."""

    thread_id: str = Field(..., min_length=1)
    approved: bool = Field(default=True)
    note: Optional[str] = Field(default=None)


class ProfileUpdateRequest(BaseModel):
    """Request body for updating candidate preferences in profile.json."""

    target_roles: List[str] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)
    years_experience: float = Field(default=0.0, ge=0.0)
    max_experience_years: float = Field(default=3.0, ge=0.0)
    locations: List[str] = Field(default_factory=lambda: ["Remote"])
    include_keywords: List[str] = Field(default_factory=list)
    exclude_keywords: List[str] = Field(default_factory=list)


class AgentRuntimeManager:
    """Manages reusable per-user JobSearchAgent instances with bounded LRU memory and SQLite HITL."""

    def __init__(
        self,
        csv_path: Path | str = DEFAULT_CSV_PATH,
        checkpoint_path: Optional[Path | str] = None,
        max_cached_agents: int = 4,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.max_cached_agents = max(1, int(max_cached_agents))
        if checkpoint_path is not None:
            self.checkpoint_path: Optional[Path] = Path(checkpoint_path)
        else:
            env_ckpt = os.getenv("JOB_CHECKPOINT_PATH", "").strip()
            self.checkpoint_path = Path(env_ckpt) if env_ckpt else DEFAULT_CHECKPOINT_PATH
        self._agents: "OrderedDict[Any, JobSearchAgent]" = OrderedDict()
        self._thread_agents: Dict[str, tuple[str, JobSearchAgent]] = {}
        self._locks: Dict[Any, asyncio.Lock] = {}

    def _ensure_thread_table(self) -> None:
        if self.checkpoint_path is None:
            return
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self.checkpoint_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_thread_configs (
                    thread_id TEXT PRIMARY KEY,
                    require_save_approval INTEGER NOT NULL,
                    include_csv_tools INTEGER NOT NULL,
                    requested_jobs INTEGER NOT NULL DEFAULT 1,
                    owner_id TEXT NOT NULL DEFAULT '',
                    workspace_key TEXT NOT NULL DEFAULT 'default',
                    profile_path TEXT NOT NULL DEFAULT '',
                    csv_path TEXT NOT NULL DEFAULT ''
                )
                """
            )
            existing_cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(agent_thread_configs)").fetchall()
            }
            migrations = [
                ("owner_id", "TEXT NOT NULL DEFAULT ''"),
                ("workspace_key", "TEXT NOT NULL DEFAULT 'default'"),
                ("profile_path", "TEXT NOT NULL DEFAULT ''"),
                ("csv_path", "TEXT NOT NULL DEFAULT ''"),
            ]
            for col_name, col_def in migrations:
                if col_name not in existing_cols:
                    conn.execute(
                        f"ALTER TABLE agent_thread_configs ADD COLUMN {col_name} {col_def}"
                    )

    def _save_thread_metadata(
        self,
        *,
        thread_id: str,
        require_save_approval: bool,
        include_csv_tools: bool,
        requested_jobs: int,
        owner_id: str = "",
        workspace_key: str = "default",
        profile_path: Optional[Path | str] = None,
        csv_path: Optional[Path | str] = None,
    ) -> None:
        if self.checkpoint_path is None:
            return
        self._ensure_thread_table()
        with sqlite3.connect(str(self.checkpoint_path)) as conn:
            conn.execute(
                """
                INSERT INTO agent_thread_configs (
                    thread_id, require_save_approval, include_csv_tools, requested_jobs,
                    owner_id, workspace_key, profile_path, csv_path
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    require_save_approval = excluded.require_save_approval,
                    include_csv_tools = excluded.include_csv_tools,
                    requested_jobs = excluded.requested_jobs,
                    owner_id = excluded.owner_id,
                    workspace_key = excluded.workspace_key,
                    profile_path = excluded.profile_path,
                    csv_path = excluded.csv_path
                """,
                (
                    thread_id,
                    int(require_save_approval),
                    int(include_csv_tools),
                    int(requested_jobs),
                    owner_id,
                    workspace_key,
                    str(profile_path) if profile_path else "",
                    str(csv_path) if csv_path else "",
                ),
            )

    def _load_thread_metadata(self, thread_id: str) -> Optional[Dict[str, Any]]:
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            return None
        self._ensure_thread_table()
        with sqlite3.connect(str(self.checkpoint_path)) as conn:
            row = conn.execute(
                """
                SELECT require_save_approval, include_csv_tools, requested_jobs,
                       owner_id, workspace_key, profile_path, csv_path
                FROM agent_thread_configs
                WHERE thread_id = ?
                """,
                (thread_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "require_save_approval": bool(row[0]),
            "include_csv_tools": bool(row[1]),
            "requested_jobs": int(row[2]),
            "owner_id": row[3] or "",
            "workspace_key": row[4] or "default",
            "profile_path": row[5] or "",
            "csv_path": row[6] or "",
        }

    async def _evict_oldest_idle_if_needed(self) -> None:
        """Close the least-recently-used idle agent if the in-memory cache reaches capacity."""
        while len(self._agents) >= self.max_cached_agents:
            victim_key = None
            for candidate_key in list(self._agents.keys()):
                lock = self._locks.get(candidate_key)
                if lock is None or not lock.locked():
                    victim_key = candidate_key
                    break
            if victim_key is None:
                # All cached agents are actively executing; do not interrupt mid-flight runs.
                break
            victim_agent = self._agents.pop(victim_key)
            self._locks.pop(victim_key, None)
            for tid, (_, cached_agent) in list(self._thread_agents.items()):
                if cached_agent is victim_agent:
                    self._thread_agents.pop(tid, None)
            await victim_agent.aclose()

    async def get_agent(
        self,
        *,
        require_save_approval: bool = False,
        include_csv_tools: bool = True,
        workspace_key: str = "default",
        profile_path: Optional[Path | str] = None,
        csv_path: Optional[Path | str] = None,
        user_id: Optional[str] = None,
    ) -> tuple[JobSearchAgent, asyncio.Lock]:
        key = (workspace_key, require_save_approval, include_csv_tools)
        legacy_key = (require_save_approval, include_csv_tools)
        lookup_key = key if key in self._agents else (legacy_key if legacy_key in self._agents else None)
        if lookup_key is not None:
            self._agents.move_to_end(lookup_key)
            return self._agents[lookup_key], self._locks[lookup_key]

        await self._evict_oldest_idle_if_needed()
        agent = JobSearchAgent(
            csv_path=csv_path or self.csv_path,
            profile_path=profile_path,
            include_csv_tools=include_csv_tools,
            require_save_approval=require_save_approval,
            checkpoint_path=self.checkpoint_path,
            user_id=user_id,
        )
        await agent.initialize()
        self._agents[key] = agent
        self._locks[key] = asyncio.Lock()
        return agent, self._locks[key]

    def register_thread(
        self,
        thread_id: str,
        agent: JobSearchAgent,
        *,
        owner_id: str = "",
        workspace_key: str = "default",
    ) -> None:
        self._thread_agents[thread_id] = (owner_id, agent)
        self._save_thread_metadata(
            thread_id=thread_id,
            require_save_approval=agent.require_save_approval,
            include_csv_tools=agent.include_csv_tools,
            requested_jobs=agent.runguard.requested_jobs,
            owner_id=owner_id,
            workspace_key=workspace_key,
            profile_path=agent.profile_path,
            csv_path=agent.csv_path,
        )

    def get_agent_for_thread(self, thread_id: str) -> Optional[JobSearchAgent]:
        entry = self._thread_agents.get(thread_id)
        return entry[1] if entry is not None else None

    async def resolve_agent_for_thread(
        self,
        thread_id: str,
        *,
        expected_owner_id: Optional[str] = None,
    ) -> Optional[tuple[JobSearchAgent, asyncio.Lock]]:
        """Resolve an active or persisted thread_id with ownership verification."""
        cached_entry = self._thread_agents.get(thread_id)
        if cached_entry is not None:
            cached_owner, cached = cached_entry
            if expected_owner_id is not None and cached_owner != expected_owner_id:
                return None
            for k, a in self._agents.items():
                if a is cached:
                    self._agents.move_to_end(k)
                    return cached, self._locks.setdefault(k, asyncio.Lock())
            fallback_key = ("default", cached.require_save_approval, cached.include_csv_tools)
            return cached, self._locks.setdefault(fallback_key, asyncio.Lock())

        meta = self._load_thread_metadata(thread_id)
        if meta is None:
            return None
        if expected_owner_id is not None and meta["owner_id"] and meta["owner_id"] != expected_owner_id:
            return None

        agent, lock = await self.get_agent(
            require_save_approval=meta["require_save_approval"],
            include_csv_tools=meta["include_csv_tools"],
            workspace_key=meta["workspace_key"],
            profile_path=meta["profile_path"] or None,
            csv_path=meta["csv_path"] or None,
            user_id=meta["owner_id"] or None,
        )
        ckpt_tuple = await agent.checkpointer.aget_tuple({"configurable": {"thread_id": thread_id}})
        if ckpt_tuple is None:
            return None

        agent.runguard.configure_query(target_jobs=meta["requested_jobs"])
        self._thread_agents[thread_id] = (meta["owner_id"], agent)
        return agent, lock

    async def invalidate_workspace(self, workspace_key: str) -> None:
        """Close and remove cached agents only for the specified user/guest workspace."""
        for key in list(self._agents.keys()):
            matches = (isinstance(key, tuple) and len(key) == 3 and key[0] == workspace_key) or (
                workspace_key == "default" and isinstance(key, tuple) and len(key) == 2
            )
            if matches:
                agent = self._agents.pop(key)
                self._locks.pop(key, None)
                for tid, (_, cached_agent) in list(self._thread_agents.items()):
                    if cached_agent is agent:
                        self._thread_agents.pop(tid, None)
                await agent.aclose()

    async def invalidate_agents(self) -> None:
        """Close and clear all cached agents so updated profile.json is loaded cleanly."""
        for agent in list(self._agents.values()):
            await agent.aclose()
        self._agents.clear()
        self._locks.clear()

    async def aclose(self) -> None:
        """Close all managed agent checkpointer connections cleanly."""
        await self.invalidate_agents()
        self._thread_agents.clear()


def _get_csv_path() -> Path:
    return Path(os.getenv("JOB_CSV_PATH", str(DEFAULT_CSV_PATH)))


def _get_profile_path() -> Path:
    return Path(os.getenv("JOB_PROFILE_PATH", str(PROFILE_PATH)))


def _get_checkpoint_path() -> Path:
    return Path(os.getenv("JOB_CHECKPOINT_PATH", str(DEFAULT_CHECKPOINT_PATH)))


def _get_auth_db_path() -> Path:
    env_auth = os.getenv("JOB_AUTH_DB_PATH", "").strip()
    if env_auth:
        return Path(env_auth)
    return _get_checkpoint_path().parent / "auth.db"


def _is_https_request(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return proto == "https" or request.url.scheme == "https"


def _set_session_cookie(response: Response, request: Request, token: str, max_age: int) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=max_age,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request),
        path="/",
    )


def _clear_session_cookie(response: Response, request: Request) -> None:
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request),
        path="/",
    )


def _auth_payload(workspace: WorkspaceContext, *, require_auth: bool) -> Dict[str, Any]:
    return {
        "authenticated": True,
        "require_auth": require_auth,
        "mode": workspace.mode,
        "user": (
            {
                "id": workspace.subject_id,
                "email": workspace.email,
                "name": workspace.display_name,
            }
            if workspace.mode == "user"
            else None
        ),
        "guest": (
            {
                "runs_used": workspace.runs_used,
                "runs_limit": workspace.runs_limit,
                "has_active_hitl": bool(workspace.active_thread_id),
            }
            if workspace.mode == "guest"
            else None
        ),
    }


def create_app(
    *,
    frontend_dist_dir: Optional[Path] = None,
    runtime_manager: Optional[AgentRuntimeManager] = None,
    auth_store: Optional[AuthStore] = None,
    require_profile: bool = True,
    require_auth: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    manager = runtime_manager or AgentRuntimeManager(
        csv_path=_get_csv_path(),
        checkpoint_path=_get_checkpoint_path(),
    )
    resolved_auth_store = auth_store or AuthStore(
        db_path=_get_auth_db_path(),
        state_root=_get_checkpoint_path().parent,
    )

    def _resolve_workspace(request: Request, *, strict: bool = True) -> Optional[WorkspaceContext]:
        if not require_auth:
            return WorkspaceContext(
                mode="local",
                subject_id="local",
                workspace_key="default",
                display_name="Local User",
                email=None,
                profile_path=_get_profile_path(),
                csv_path=_get_csv_path(),
                is_persistent=True,
            )
        token = request.cookies.get(SESSION_COOKIE_NAME)
        ws = resolved_auth_store.resolve_workspace(token)
        if ws is None and strict:
            raise HTTPException(status_code=401, detail="Please sign in or continue as guest.")
        return ws

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await manager.aclose()

    app = FastAPI(
        title="JobSearchAgent API",
        description="Autonomous LangGraph Job-Search Agent with Dual MCP, RunGuard HITL & Langfuse Observability",
        version="0.1.0",
        lifespan=lifespan,
    )

    cors_raw = os.getenv("CORS_ORIGINS", "*")
    cors_origins = [origin.strip() for origin in cors_raw.split(",") if origin.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["*"],
        allow_credentials=cors_origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.agent_manager = manager
    app.state.auth_store = resolved_auth_store

    @app.get("/api/health")
    async def health(request: Request) -> Dict[str, Any]:
        ws = _resolve_workspace(request, strict=False)
        profile_path = ws.profile_path if ws is not None else _get_profile_path()
        csv_path = ws.csv_path if ws is not None else _get_csv_path()
        firecrawl_key = os.getenv("FIRECRAWL_API_KEY", "").strip()
        transport = os.getenv("FIRECRAWL_MCP_TRANSPORT", "streamable_http").strip().lower()
        return {
            "status": "ok",
            "model": os.getenv("GROQ_AGENT_MODEL", "openai/gpt-oss-120b"),
            "langfuse_enabled": is_langfuse_configured(),
            "firecrawl_transport": transport if firecrawl_key else "fixture_fallback",
            "profile_exists": profile_path.exists(),
            "csv_exists": csv_path.exists(),
            "auth_required": require_auth,
        }

    @app.get("/api/auth/me")
    async def auth_me(request: Request) -> Dict[str, Any]:
        ws = _resolve_workspace(request, strict=False)
        if ws is None:
            return {
                "authenticated": False,
                "require_auth": require_auth,
                "mode": None,
                "user": None,
                "guest": None,
            }
        return _auth_payload(ws, require_auth=require_auth)

    @app.post("/api/auth/register")
    async def auth_register(payload: RegisterRequest, request: Request, response: Response) -> Dict[str, Any]:
        try:
            user = resolved_auth_store.register_user(
                email=payload.email,
                name=payload.name,
                password=payload.password,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        token = resolved_auth_store.issue_token(
            mode="user",
            subject_id=user["id"],
            max_age_seconds=USER_COOKIE_MAX_AGE,
        )
        _set_session_cookie(response, request, token, USER_COOKIE_MAX_AGE)
        ws = resolved_auth_store.resolve_workspace(token)
        assert ws is not None
        return _auth_payload(ws, require_auth=require_auth)

    @app.post("/api/auth/login")
    async def auth_login(payload: LoginRequest, request: Request, response: Response) -> Dict[str, Any]:
        user = resolved_auth_store.authenticate_user(email=payload.email, password=payload.password)
        if user is None:
            raise HTTPException(status_code=401, detail="Invalid email or password.")

        token = resolved_auth_store.issue_token(
            mode="user",
            subject_id=user["id"],
            max_age_seconds=USER_COOKIE_MAX_AGE,
        )
        _set_session_cookie(response, request, token, USER_COOKIE_MAX_AGE)
        ws = resolved_auth_store.resolve_workspace(token)
        assert ws is not None
        return _auth_payload(ws, require_auth=require_auth)

    @app.post("/api/auth/guest")
    async def auth_guest(request: Request, response: Response) -> Dict[str, Any]:
        guest = resolved_auth_store.create_guest_trial()
        token = resolved_auth_store.issue_token(
            mode="guest",
            subject_id=guest["id"],
            max_age_seconds=GUEST_COOKIE_MAX_AGE,
        )
        _set_session_cookie(response, request, token, GUEST_COOKIE_MAX_AGE)
        ws = resolved_auth_store.resolve_workspace(token)
        assert ws is not None
        return _auth_payload(ws, require_auth=require_auth)

    @app.post("/api/auth/logout")
    async def auth_logout(request: Request, response: Response) -> Dict[str, Any]:
        _clear_session_cookie(response, request)
        return {"status": "logged_out", "authenticated": False}

    @app.get("/api/profile")
    async def get_profile(request: Request) -> Dict[str, Any]:
        ws = _resolve_workspace(request)
        assert ws is not None
        if ws.profile_path.exists():
            data = json.loads(ws.profile_path.read_text(encoding="utf-8"))
            return {"exists": True, "profile": data}
        default_profile = UserProfile().model_dump()
        return {"exists": False, "profile": default_profile}

    @app.put("/api/profile")
    async def update_profile(payload: ProfileUpdateRequest, request: Request) -> Dict[str, Any]:
        ws = _resolve_workspace(request)
        assert ws is not None
        ws.profile_path.parent.mkdir(parents=True, exist_ok=True)
        profile = UserProfile(**payload.model_dump())
        ws.profile_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
        await manager.invalidate_workspace(ws.workspace_key)
        return {"status": "saved", "profile": profile.model_dump()}

    @app.delete("/api/profile")
    async def delete_profile(request: Request) -> Dict[str, Any]:
        ws = _resolve_workspace(request)
        assert ws is not None
        if ws.profile_path.exists():
            ws.profile_path.unlink(missing_ok=True)
        await manager.invalidate_workspace(ws.workspace_key)
        return {
            "status": "deleted",
            "exists": False,
            "profile": UserProfile().model_dump(),
        }

    @app.post("/api/profile/upload")
    async def upload_resume(request: Request, file: UploadFile = File(...)) -> Dict[str, Any]:
        ws = _resolve_workspace(request)
        assert ws is not None
        filename = file.filename or "resume.txt"
        suffix = Path(filename).suffix.lower() or ".txt"
        if suffix not in (".pdf", ".txt", ".md", ".tex", ".latex"):
            raise HTTPException(
                status_code=400,
                detail="Unsupported file format. Upload .pdf, .txt, .md, or .tex",
            )

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        try:
            resume_text = extract_text_from_file(tmp_path)
            is_pdf = suffix == ".pdf"
            has_images = pdf_has_embedded_images(tmp_path) if is_pdf else False
            validation = validate_resume_text(
                resume_text,
                is_pdf=is_pdf,
                has_pdf_images=has_images,
            )
            if not validation.is_valid:
                raise HTTPException(status_code=400, detail=validation.reason)

            profile = extract_profile_with_llm(resume_text)
            verified_skills, rejected_skills = verify_skills_in_resume(profile.skills, resume_text)
            if not verified_skills:
                raise HTTPException(
                    status_code=400,
                    detail="No verifiable technical or domain skills matched the uploaded file. Please upload a valid resume.",
                )
            profile.skills = verified_skills

            ws.profile_path.parent.mkdir(parents=True, exist_ok=True)
            ws.profile_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
            await manager.invalidate_workspace(ws.workspace_key)
            return {
                "status": "saved",
                "profile": profile.model_dump(),
                "rejected_unverified_skills": rejected_skills,
                "extracted_chars": len(resume_text),
                "validation": validation.model_dump(),
            }
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Resume upload processing failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def _load_ws_profile(ws: WorkspaceContext) -> Optional[Dict[str, Any]]:
        if ws.profile_path.exists():
            try:
                data = json.loads(ws.profile_path.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else None
            except Exception:
                return None
        return None

    @app.get("/api/jobs")
    async def list_jobs(request: Request) -> Dict[str, Any]:
        ws = _resolve_workspace(request)
        assert ws is not None
        store = CSVJobStore(csv_path=ws.csv_path)
        jobs = store.read_saved_jobs()
        ws_profile = _load_ws_profile(ws)
        # Reverse so newest saved jobs appear first
        jobs_newest = list(reversed(jobs))
        scores: List[int] = []
        for row in jobs_newest:
            if ws_profile is not None and row.get("missing_skills"):
                cleaned_missing = filter_missing_skills(
                    row.get("missing_skills", ""),
                    candidate_skills=ws_profile.get("skills", []) or [],
                    target_roles=ws_profile.get("target_roles", []) or [],
                    matched_skills=row.get("matched_skills", ""),
                )
                row["missing_skills"] = ", ".join(cleaned_missing)
            try:
                scores.append(int(float(row.get("match_score", 0))))
            except (TypeError, ValueError):
                pass
        avg_score = round(sum(scores) / len(scores), 1) if scores else 0.0
        return {
            "total": len(jobs_newest),
            "average_score": avg_score,
            "jobs": jobs_newest,
        }

    @app.post("/api/jobs")
    async def save_job_manual(payload: SaveJobRequest, request: Request) -> Dict[str, Any]:
        """Save a job row directly to the active workspace's CSV shortlist (1-click UI save)."""
        ws = _resolve_workspace(request)
        assert ws is not None
        store = CSVJobStore(csv_path=ws.csv_path, threshold=0)
        return store.save_job(
            url=payload.url,
            title=payload.title,
            company=payload.company or "Unknown",
            location=payload.location or "Remote",
            match_score=payload.match_score,
            matched_skills=payload.matched_skills,
            missing_skills=payload.missing_skills,
            reason=payload.reason,
            posted_date=payload.posted_date,
            profile=_load_ws_profile(ws),
        )

    @app.delete("/api/jobs")
    async def delete_saved_job(url: str, request: Request) -> Dict[str, Any]:
        """Delete a saved job row by URL from the active workspace's CSV shortlist."""
        ws = _resolve_workspace(request)
        assert ws is not None
        store = CSVJobStore(csv_path=ws.csv_path)
        res = store.delete_job(url)
        if res.get("status") == "not_found":
            raise HTTPException(status_code=404, detail=res.get("message", "Job not found."))
        return res

    @app.get("/api/jobs/export")
    async def export_jobs_csv(request: Request) -> FileResponse:
        ws = _resolve_workspace(request)
        assert ws is not None
        CSVJobStore(csv_path=ws.csv_path)  # ensures header exists
        return FileResponse(
            path=str(ws.csv_path),
            filename="jobs.csv",
            media_type="text/csv",
        )

    @app.post("/api/agent/run")
    async def run_agent_endpoint(payload: AgentRunRequest, request: Request) -> Dict[str, Any]:
        ws = _resolve_workspace(request)
        assert ws is not None
        if require_profile and not ws.profile_path.exists():
            raise HTTPException(
                status_code=400,
                detail="Upload your resume first.",
            )

        consumed_guest_slot = False
        if ws.mode == "guest":
            if not resolved_auth_store.try_consume_guest_run(ws.subject_id):
                raise HTTPException(
                    status_code=403,
                    detail="Guest demo run completed. Create a free account or sign in to continue searching and save jobs.",
                )
            consumed_guest_slot = True

        try:
            agent, lock = await manager.get_agent(
                require_save_approval=payload.require_save_approval,
                include_csv_tools=payload.include_csv_tools,
                workspace_key=ws.workspace_key,
                profile_path=ws.profile_path,
                csv_path=ws.csv_path,
                user_id=ws.subject_id,
            )
            question_for_agent = payload.question
            lower_q = question_for_agent.lower()
            should_auto_save = (
                payload.auto_save
                and "don't save" not in lower_q
                and "do not save" not in lower_q
            )
            if should_auto_save and payload.require_save_approval:
                question_for_agent += (
                    "\n\n(Auto-save is enabled: automatically call `save_job_to_csv` for any evaluated role with match_score >= 60.)"
                )
            elif should_auto_save and not payload.require_save_approval and "save" not in lower_q:
                question_for_agent += (
                    "\n\n(Do not waste turns calling `save_job_to_csv`; the backend saves qualifying roles automatically from your final evaluated list.)"
                )
            async with lock:
                result = await agent.arun(
                    question_for_agent,
                    max_steps=payload.max_steps,
                    target_jobs=payload.target_jobs,
                    thread_id=payload.thread_id,
                )

            ws_profile = _load_ws_profile(ws)
            if ws_profile is not None and result.get("jobs"):
                sanitized_jobs = []
                for job in result["jobs"]:
                    clean_job = dict(job)
                    clean_job["missing_skills"] = filter_missing_skills(
                        clean_job.get("missing_skills", []),
                        candidate_skills=ws_profile.get("skills", []) or [],
                        target_roles=ws_profile.get("target_roles", []) or [],
                        matched_skills=clean_job.get("matched_skills", []),
                    )
                    sanitized_jobs.append(clean_job)
                result = {**result, "jobs": sanitized_jobs}

            if should_auto_save and not payload.require_save_approval and not result.get("interrupted"):
                store = CSVJobStore(csv_path=ws.csv_path, threshold=SAVE_THRESHOLD)
                auto_saved = 0
                for job in result.get("jobs") or []:
                    url = str(job.get("url") or "").strip()
                    score = job.get("match_score")
                    if not url or score is None:
                        continue
                    try:
                        score_int = int(score)
                    except (TypeError, ValueError):
                        continue
                    if score_int < SAVE_THRESHOLD:
                        continue
                    save_res = store.save_job(
                        url=url,
                        title=str(job.get("title") or "Untitled Role"),
                        company=str(job.get("company") or "Unknown"),
                        location=str(job.get("location") or "Remote"),
                        match_score=score_int,
                        matched_skills=job.get("matched_skills") or [],
                        missing_skills=job.get("missing_skills") or [],
                        reason=str(job.get("reason") or ""),
                        profile=ws_profile,
                        reject_aggregator_urls=True,
                    )
                    if save_res.get("status") == "saved":
                        auto_saved += 1
                result = {**result, "auto_saved_count": auto_saved}
            if result.get("thread_id"):
                manager.register_thread(
                    result["thread_id"],
                    agent,
                    owner_id=ws.subject_id,
                    workspace_key=ws.workspace_key,
                )
            if ws.mode == "guest":
                active_tid = result.get("thread_id") if result.get("interrupted") else None
                resolved_auth_store.set_guest_active_thread(ws.subject_id, active_tid)
                result = {
                    **result,
                    "guest": {
                        "runs_used": 1,
                        "runs_limit": ws.runs_limit,
                        "has_active_hitl": bool(active_tid),
                    },
                }
            return result
        except HTTPException:
            if consumed_guest_slot:
                resolved_auth_store.rollback_guest_run(ws.subject_id)
            raise
        except Exception as exc:
            if consumed_guest_slot:
                resolved_auth_store.rollback_guest_run(ws.subject_id)
            logger.exception("Agent run failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/agent/resume")
    async def resume_agent_endpoint(payload: AgentResumeRequest, request: Request) -> Dict[str, Any]:
        ws = _resolve_workspace(request)
        assert ws is not None
        if ws.mode == "guest" and not resolved_auth_store.can_guest_resume_thread(
            ws.subject_id, payload.thread_id
        ):
            raise HTTPException(
                status_code=403,
                detail="This guest demo thread is no longer active. Please create an account or sign in to continue.",
            )

        resolved = await manager.resolve_agent_for_thread(
            payload.thread_id,
            expected_owner_id=ws.subject_id if require_auth else None,
        )
        if resolved is None:
            raise HTTPException(
                status_code=404,
                detail=f"No active checkpoint found for thread_id '{payload.thread_id}'.",
            )
        agent, lock = resolved
        try:
            decision: Dict[str, Any] = {"approved": payload.approved}
            if payload.note:
                decision["note"] = payload.note
            async with lock:
                result = await agent.aresume(payload.thread_id, decision=decision)
            if ws.mode == "guest":
                active_tid = result.get("thread_id") if result.get("interrupted") else None
                resolved_auth_store.set_guest_active_thread(ws.subject_id, active_tid)
                result = {
                    **result,
                    "guest": {
                        "runs_used": 1,
                        "runs_limit": ws.runs_limit,
                        "has_active_hitl": bool(active_tid),
                    },
                }
            return result
        except Exception as exc:
            logger.exception("Agent resume failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    dist_dir = frontend_dist_dir or DEFAULT_FRONTEND_DIST
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not Found")
            target = (dist_dir / full_path).resolve()
            if full_path and target.is_file() and str(target).startswith(str(dist_dir.resolve())):
                return FileResponse(str(target))
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()


def main() -> None:
    """Run FastAPI server via Uvicorn."""
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("jobsearchagent.api:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
