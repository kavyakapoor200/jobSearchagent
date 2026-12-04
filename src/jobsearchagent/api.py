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
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from jobsearchagent.agent import PROFILE_PATH, JobSearchAgent, load_user_profile
from jobsearchagent.csv_tools import CSVJobStore, DEFAULT_CSV_PATH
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
    thread_id: Optional[str] = Field(default=None)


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
    """Manages reusable JobSearchAgent instances with persistent SQLite HITL checkpointing."""

    def __init__(
        self,
        csv_path: Path | str = DEFAULT_CSV_PATH,
        checkpoint_path: Optional[Path | str] = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        if checkpoint_path is not None:
            self.checkpoint_path: Optional[Path] = Path(checkpoint_path)
        else:
            env_ckpt = os.getenv("JOB_CHECKPOINT_PATH", "").strip()
            self.checkpoint_path = Path(env_ckpt) if env_ckpt else DEFAULT_CHECKPOINT_PATH
        self._agents: Dict[tuple[bool, bool], JobSearchAgent] = {}
        self._thread_agents: Dict[str, JobSearchAgent] = {}
        self._locks: Dict[tuple[bool, bool], asyncio.Lock] = {}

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
                    requested_jobs INTEGER NOT NULL DEFAULT 1
                )
                """
            )

    def _save_thread_metadata(
        self,
        *,
        thread_id: str,
        require_save_approval: bool,
        include_csv_tools: bool,
        requested_jobs: int,
    ) -> None:
        if self.checkpoint_path is None:
            return
        self._ensure_thread_table()
        with sqlite3.connect(str(self.checkpoint_path)) as conn:
            conn.execute(
                """
                INSERT INTO agent_thread_configs (thread_id, require_save_approval, include_csv_tools, requested_jobs)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    require_save_approval = excluded.require_save_approval,
                    include_csv_tools = excluded.include_csv_tools,
                    requested_jobs = excluded.requested_jobs
                """,
                (thread_id, int(require_save_approval), int(include_csv_tools), int(requested_jobs)),
            )

    def _load_thread_metadata(self, thread_id: str) -> Optional[tuple[bool, bool, int]]:
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            return None
        self._ensure_thread_table()
        with sqlite3.connect(str(self.checkpoint_path)) as conn:
            row = conn.execute(
                "SELECT require_save_approval, include_csv_tools, requested_jobs FROM agent_thread_configs WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        if not row:
            return None
        return bool(row[0]), bool(row[1]), int(row[2])

    async def get_agent(
        self,
        *,
        require_save_approval: bool = False,
        include_csv_tools: bool = True,
    ) -> tuple[JobSearchAgent, asyncio.Lock]:
        key = (require_save_approval, include_csv_tools)
        if key not in self._agents:
            agent = JobSearchAgent(
                csv_path=self.csv_path,
                include_csv_tools=include_csv_tools,
                require_save_approval=require_save_approval,
                checkpoint_path=self.checkpoint_path,
            )
            await agent.initialize()
            self._agents[key] = agent
            self._locks[key] = asyncio.Lock()
        return self._agents[key], self._locks[key]

    def register_thread(self, thread_id: str, agent: JobSearchAgent) -> None:
        self._thread_agents[thread_id] = agent
        self._save_thread_metadata(
            thread_id=thread_id,
            require_save_approval=agent.require_save_approval,
            include_csv_tools=agent.include_csv_tools,
            requested_jobs=agent.runguard.requested_jobs,
        )

    def get_agent_for_thread(self, thread_id: str) -> Optional[JobSearchAgent]:
        return self._thread_agents.get(thread_id)

    async def resolve_agent_for_thread(self, thread_id: str) -> Optional[tuple[JobSearchAgent, asyncio.Lock]]:
        """Resolve an active or persisted thread_id (survives server/container restarts)."""
        cached = self._thread_agents.get(thread_id)
        if cached is not None:
            key = (cached.require_save_approval, cached.include_csv_tools)
            lock = self._locks.setdefault(key, asyncio.Lock())
            return cached, lock

        meta = self._load_thread_metadata(thread_id)
        if meta is None:
            return None

        require_save_approval, include_csv_tools, requested_jobs = meta
        agent, lock = await self.get_agent(
            require_save_approval=require_save_approval,
            include_csv_tools=include_csv_tools,
        )
        # Verify checkpoint state exists in checkpointer before resuming
        ckpt_tuple = await agent.checkpointer.aget_tuple({"configurable": {"thread_id": thread_id}})
        if ckpt_tuple is None:
            return None

        agent.runguard.configure_query(target_jobs=requested_jobs)
        self._thread_agents[thread_id] = agent
        return agent, lock

    async def invalidate_agents(self) -> None:
        """Close and clear cached agents so updated profile.json is loaded on the next run."""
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


def create_app(
    *,
    frontend_dist_dir: Optional[Path] = None,
    runtime_manager: Optional[AgentRuntimeManager] = None,
    require_profile: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    manager = runtime_manager or AgentRuntimeManager(
        csv_path=_get_csv_path(),
        checkpoint_path=_get_checkpoint_path(),
    )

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

    @app.get("/api/health")
    async def health() -> Dict[str, Any]:
        profile_path = _get_profile_path()
        csv_path = _get_csv_path()
        firecrawl_key = os.getenv("FIRECRAWL_API_KEY", "").strip()
        transport = os.getenv("FIRECRAWL_MCP_TRANSPORT", "streamable_http").strip().lower()
        return {
            "status": "ok",
            "model": os.getenv("GROQ_AGENT_MODEL", "openai/gpt-oss-120b"),
            "langfuse_enabled": is_langfuse_configured(),
            "firecrawl_transport": transport if firecrawl_key else "fixture_fallback",
            "profile_exists": profile_path.exists(),
            "csv_exists": csv_path.exists(),
        }

    @app.get("/api/profile")
    async def get_profile() -> Dict[str, Any]:
        profile_path = _get_profile_path()
        if profile_path.exists():
            data = json.loads(profile_path.read_text(encoding="utf-8"))
            return {"exists": True, "profile": data}
        default_profile = UserProfile().model_dump()
        return {"exists": False, "profile": default_profile}

    @app.put("/api/profile")
    async def update_profile(payload: ProfileUpdateRequest) -> Dict[str, Any]:
        profile_path = _get_profile_path()
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        profile = UserProfile(**payload.model_dump())
        profile_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
        await manager.invalidate_agents()
        return {"status": "saved", "profile": profile.model_dump()}

    @app.delete("/api/profile")
    async def delete_profile() -> Dict[str, Any]:
        profile_path = _get_profile_path()
        if profile_path.exists():
            profile_path.unlink(missing_ok=True)
        await manager.invalidate_agents()
        return {
            "status": "deleted",
            "exists": False,
            "profile": UserProfile().model_dump(),
        }

    @app.post("/api/profile/upload")
    async def upload_resume(file: UploadFile = File(...)) -> Dict[str, Any]:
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

            profile_path = _get_profile_path()
            profile_path.parent.mkdir(parents=True, exist_ok=True)
            profile_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
            await manager.invalidate_agents()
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

    @app.get("/api/jobs")
    async def list_jobs() -> Dict[str, Any]:
        store = CSVJobStore(csv_path=_get_csv_path())
        jobs = store.read_saved_jobs()
        # Reverse so newest saved jobs appear first
        jobs_newest = list(reversed(jobs))
        scores: List[int] = []
        for row in jobs_newest:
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

    @app.get("/api/jobs/export")
    async def export_jobs_csv() -> FileResponse:
        csv_path = _get_csv_path()
        CSVJobStore(csv_path=csv_path)  # ensures header exists
        return FileResponse(
            path=str(csv_path),
            filename="jobs.csv",
            media_type="text/csv",
        )

    @app.post("/api/agent/run")
    async def run_agent_endpoint(payload: AgentRunRequest) -> Dict[str, Any]:
        if require_profile and not _get_profile_path().exists():
            raise HTTPException(
                status_code=400,
                detail="Upload your resume first.",
            )
        try:
            agent, lock = await manager.get_agent(
                require_save_approval=payload.require_save_approval,
                include_csv_tools=payload.include_csv_tools,
            )
            async with lock:
                result = await agent.arun(
                    payload.question,
                    max_steps=payload.max_steps,
                    target_jobs=payload.target_jobs,
                    thread_id=payload.thread_id,
                )
            if result.get("thread_id"):
                manager.register_thread(result["thread_id"], agent)
            return result
        except Exception as exc:
            logger.exception("Agent run failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/agent/resume")
    async def resume_agent_endpoint(payload: AgentResumeRequest) -> Dict[str, Any]:
        resolved = await manager.resolve_agent_for_thread(payload.thread_id)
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
                return await agent.aresume(payload.thread_id, decision=decision)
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
