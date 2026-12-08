# 🤖 Autonomous AI Job-Search Agent (LangGraph, Dual MCP, FastAPI, React, Langfuse & AWS CI/CD)

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph%20%2B%20SQLite%20HITL-orange.svg)](https://github.com/langchain-ai/langgraph)
[![MCP](https://img.shields.io/badge/Protocol-Streamable%20HTTP%20%2B%20stdio%20MCP-purple.svg)](https://modelcontextprotocol.io/)
[![DeepEval](https://img.shields.io/badge/Evals-DeepEval%20%2B%2061%20CI%20Tests-brightgreen.svg)](https://github.com/confident-ai/deepeval)
[![Langfuse](https://img.shields.io/badge/Observability-Langfuse%20OTel-cyan.svg)](https://langfuse.com/)
[![AWS](https://img.shields.io/badge/Deploy-AWS%20EC2%20%7C%20ECR%20%7C%20SSM-FF9900.svg)](./docs/AWS_EC2_DEPLOY.md)
[![LLM](https://img.shields.io/badge/Inference-Groq-black.svg)](https://groq.com/)

An end-to-end, production-grade full-stack **Autonomous AI Job-Search Agent** built on **LangGraph** (with **SQLite `AsyncSqliteSaver`** checkpointing & native **Human-in-the-Loop interrupts**), served via **FastAPI + React (Vite + Tailwind)** with **first-party `HttpOnly` cookie Auth + ephemeral Guest demo mode**, powered by **Groq** inference, connected to **dual Model Context Protocol (MCP) servers** (Firecrawl over Streamable HTTP + custom FastMCP over `stdio`), deeply traced with **Langfuse OpenTelemetry**, and automatically deployed to **AWS EC2** via **GitHub Actions -> Amazon ECR -> AWS SSM + Caddy HTTPS**.

The agent discovers, parses (via a **2-Stage Regex + LLM Hybrid Extractor**), evaluates, and persists qualifying AI/LLM engineering opportunities against validated candidate profiles while preventing hallucinations, rate-limit crashes, credit wastage, and duplicate entries. It is validated against a 25-golden benchmark dataset using **DeepEval** alongside **61 deterministic CI checks** for `RunGuard`, HITL, resume validation, multi-user auth/LRU caching, and Langfuse telemetry.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    Browser["React + Vite + Tailwind UI (Auth / Guest / Workspace)"] -->|"HTTPS (Caddy Reverse Proxy)"| API["FastAPI Server (14 REST APIs + SPA)"]
    API -->|"scrypt + HMAC HttpOnly Cookie"| Auth["AuthStore (auth.db Users / /tmp Guests)"]
    API -->|"LRU Cache (Max 4 Idle) + thread_id"| Agent["LangGraph ReAct Agent (Groq LLM)"]
    Profile["Validated Resume -> profile.json (Per-User / Guest)"] --> Agent
    Agent <-->|"TPM Pacing, Dedup, Dynamic Steps & interrupt()"| Guard["Unified RunGuard + Native HITL"]
    Agent -.->|"OTel Traces, Guardrail Spans & 8 Scores"| Langfuse["Langfuse Cloud Observability"]

    subgraph MultiServerMCP ["MultiServerMCPClient (Hybrid Transport)"]
        direction TB
        Agent -->|"Streamable HTTP (Zero Node.js)"| FirecrawlMCP["Firecrawl Hosted MCP (38 -> 3 Tools)"]
        Agent -->|"stdio JSON-RPC"| JobStoreMCP["JobStore MCP Server (FastMCP Python)"]
    end

    FirecrawlMCP -->|"Stage 1 Regex + Stage 2 gpt-oss-20b"| Parser["2-Stage Hybrid JD Parser"]
    FirecrawlMCP -.->|"Deterministic Replay"| Cache["Fixture Cache (data/fixtures/)"]
    JobStoreMCP -->|"Atomic Append (>=60 & Unique URL)"| CSV[("Per-User jobs.csv + checkpoints.db (EBS)")]
```

---

## ✨ Key Engineering Highlights

### 1. Hybrid Dual MCP Architecture (Streamable HTTP + `stdio`)
- **Web Retrieval (Streamable HTTP)**: Connects directly to Firecrawl's remote Streamable HTTP MCP endpoint (`https://mcp.firecrawl.dev/v2/mcp`), filtering `38` remote tools down to `3` core job-search/scrape tools (`jobs_search`, `firecrawl_search`, `firecrawl_scrape`) — keeping the backend **100% pure Python** with zero Node.js/`npx` runtime overhead (with automatic `stdio` and offline-fixture fallbacks).
- **Persistent Storage (`stdio` FastMCP)**: Custom **`JobStore` FastMCP Server** (`mcp_jobstore_server.py`) enforcing business constraints in Python server code rather than relying solely on probabilistic LLM prompts.
- **Client Management**: Connected through `langchain-mcp-adapters` with `MultiServerMCPClient`, exposing a unified flat tool interface.

### 2. Token-Minified Schemas for Groq Rate-Limits
- Raw MCP servers export massive JSON schemas (up to 20+ parameters and ~1,500 tokens per tool).
- We minified tool parameter schemas into clean Pydantic models (`url`, `query`, `location`), reducing schema footprint by **98%** and preventing Groq `429 RateLimitError` (8,000 TPM limit).

### 3. Credit-Saving Fixture Cache
- Real Firecrawl calls are deterministically saved to `data/fixtures/*.json` using content-hashed keys.
- Subsequent runs and evaluation benchmarks replay from the fixture cache instantly with zero token/credit burn.

### 4. Deterministic Business Rules
- **Save Threshold**: Strict check (`match_score >= 60`). Jobs with scores $< 60$ are rejected with an explicit reasoning string.
- **Duplicate Prevention**: Unique URL key constraint; checks existing CSV rows and skips duplicates.
- **9-Column Schema**: `url`, `title`, `company`, `location`, `posted_date`, `match_score`, `matched_skills`, `missing_skills`, `reason`, `saved_at`.
- **Out-of-Scope Guardrails**: Strictly bounded to job-search domain; requests for creative writing or weather are declined under 600 characters with 0 tool calls.

### 5. Unified `RunGuard` & Restart-Safe SQLite HITL (`agent.py`, `api.py`)
- **Proactive Groq TPM Pacing**: Maintains a rolling 60-second sliding token window (`8,000 TPM` ceiling with `1,000 TPM` safety buffer) and applies silent cooldowns before 429 rate-limit errors occur, synchronized cleanly with `ChatGroq(max_retries=3)`.
- **Persistent LangGraph HITL (`AsyncSqliteSaver` + `interrupt()` + `Command(resume=...)`)**:
  - Caps initial batches at `10` jobs and triggers a stateful `interrupt()` when a query requests `> 10` or unbounded jobs (or when `require_save_approval=True` before `save_job_to_csv`).
  - Persists graph checkpoints and thread metadata in SQLite (`checkpoints.db`, WAL mode) so paused HITL runs survive server/container restarts and resume cleanly via `agent.aresume(thread_id, {"approved": True/False})`.
- **Dynamic Step Ceiling**: Automatically scales recursion limits via `max_steps = max(8, int(capped_jobs * 2.5))` so multi-job searches never hit premature step failures.
- **Runtime Deduplication Filter**: Intercepts identical `(tool_name, sorted_args)` calls per run and returns cached results immediately with structured logging.

### 6. 2-Stage Hybrid JD Parser (`mcp_tools.py`)
- **Stage 1 (Regex Sanitation)**: Strips markdown images, link clutter, and boilerplate footers (`Similar jobs`, `Privacy Policy`, etc.) and expands the clean window to `5,500` characters so `### Requirements` blocks are never lost.
- **Stage 2 (Fast LLM Structured Extractor)**: Runs `openai/gpt-oss-20b` with Pydantic structured output (`ParsedJobDetails`) to extract `title`, `company`, `location`, `experience_years`, `experience_level`, `required_skills`, and `summary`.

### 7. Deep Langfuse Cloud Observability (`observability.py`)
- **Full OpenTelemetry Trace Waterfall**: Instruments LangGraph nodes, Groq generations, MCP tools, and nested `stage2-jd-extractor` spans via `langfuse.langchain.CallbackHandler`.
- **Guardrail Telemetry**: Emits dedicated `as_type="guardrail"` spans for `runguard.tpm_pacing`, `runguard.deduplication_hit`, `runguard.hitl_interrupt`, and `runguard.hitl_decision`.
- **HITL Session Correlation & Automated Scores**: Reuses the callback handler across `arun()` and `aresume()` keyed by `langfuse_session_id = thread_id`, and records 8 automated trace scores (`tool_calls_count`, `dedup_cache_hits`, `tpm_cooldown_count`, `requested_jobs`, `capped_jobs`, `hitl_interrupted`, `budget_exceeded`, `run_status`).
- **Zero-Overhead Fallback**: Gracefully no-ops when Langfuse credentials are unset or template placeholders.

### 8. Full-Stack UI, Resume Validation, Auth, Multi-Stage Docker & AWS EC2 CI/CD (`auth.py`, `api.py`, `frontend/`, `.github/workflows/ci-cd.yml`)
- **First-Party Session Auth & Ephemeral 1-Run Guest Demo (`auth.py`)**:
  - Uses SQLite (`auth.db` on EBS) with `scrypt`-salted password hashing + constant-time verification and **HMAC-SHA256 signed `HttpOnly; SameSite=Lax` cookies** (`Secure` over HTTPS/Caddy).
  - **Logged-In Users**: Get persistent, isolated EBS directories (`/app/state/users/<user_id>/profile.json` and `jobs.csv`) plus strict cross-user `thread_id` ownership checks on HITL resume.
  - **Guest Mode**: Uses ephemeral `/tmp/jobsearchagent_guests/<guest_id>/` storage (never saved permanently on EBS) with **1 full demo run** (Resume Upload + 1 Query + any HITL `Approve & Resume` / `Reject` steps) before prompting Sign Up / Sign In.
  - **EC2 Memory Safety (`AgentRuntimeManager`)**: Bounds initialized in-memory agents with an **LRU cache (max 4 agents)** that evicts only idle (unlocked) agents while preserving disk checkpoints and CSV/profile state.
- **Deterministic Resume Validation Gate & Profile Guard (`profile_builder.py`, `api.py`)**:
  - Pre-LLM `validate_resume_text()` distinguishes **scanned/image-only PDFs** (`< 20` words), enforces `150`–`2500` words, matches short-line headings + synonyms (`>= 3 of 5` buckets with spaced-letter normalization like `S K I L L S`), requires email/phone contact info, rejects job descriptions (`>= 2` JD markers & `< 4` sections), and preserves `.tex` headings/links.
  - Rejects uploads with `0` verified skills after `verify_skills_in_resume()`, supports `DELETE /api/profile` with per-workspace cache invalidation, and blocks `/api/agent/run` (`400: "Upload your resume first."`) until a profile exists.
- **FastAPI Backend (`api.py`)**: 14 REST endpoints (`/api/health`, `/api/auth/me`, `/api/auth/register`, `/api/auth/login`, `/api/auth/guest`, `/api/auth/logout`, `/api/profile` GET/PUT/DELETE, `/api/profile/upload`, `/api/jobs`, `/api/jobs/export`, `/api/agent/run`, `/api/agent/resume`) and static SPA serving.
- **React + Vite + Tailwind Frontend (`frontend/`)**: Clean **Sign In / Create Account / Continue as Guest** entry (`AuthView`), **Agent Workspace** (`Upload your resume first` banner, HITL Approve/Reject modal, MCP tool-call inspector, RunGuard metrics, Langfuse trace links, guest upgrade prompt), **Saved Jobs** shortlist + CSV export, and **Candidate Profile** uploader with `Refresh` and `Delete`.
- **2-Stage Pure-Python Docker & AWS CI/CD**: GitHub Actions runs **61 deterministic `pytest` checks** + React build (`ci` gate), builds the 2-stage container (`node:20-alpine` -> `python:3.11-slim`), pushes to **Amazon ECR**, and deploys to **AWS EC2** via **AWS SSM** (zero SSH port 22) with **EBS state persistence** (`/app/state`) and **Caddy HTTPS** ([deployment guide](./docs/AWS_EC2_DEPLOY.md)).

### 9. DeepEval Judge Stability (`evals/groq_judge.py`)
- Configured `GroqJudge` with `openai/gpt-oss-20b` default, `max_tokens=4096` (preventing reasoning-token truncation), schema-driven `response_format={"type": "json_object"}` with fallback, and empty-output retries.

---

## 📁 Repository Structure

```text
jobSearchagent/
├── .github/workflows/
│   └── ci-cd.yml                      # CI (61 pytest + Vite build) -> CD (ECR + EC2 SSM)
├── docs/
│   └── AWS_EC2_DEPLOY.md              # Step-by-step AWS EC2 + ECR + SSM + Caddy setup guide
├── frontend/                          # React 18 + Vite + Tailwind CSS v4 web dashboard
│   ├── src/components/
│   │   ├── AgentWorkspace.jsx         # Agent runner, HITL modal, RunGuard & Langfuse link
│   │   ├── AuthView.jsx               # Sign In, Create Account & 1-run Guest Demo UI
│   │   ├── SavedJobsView.jsx          # Saved jobs shortlist, filters & CSV export
│   │   └── ProfileView.jsx            # Resume uploader, Delete/Refresh & profile editor
│   └── package.json
├── data/
│   ├── agent_outputs_baseline.json    # Recorded agent outputs across 25 goldens
│   ├── golden_dataset.json            # 25 benchmark goldens across 5 categories
│   └── fixtures/                      # Cached JSON responses from Firecrawl MCP
├── src/
│   └── jobsearchagent/
│       ├── __init__.py
│       ├── agent.py                   # LangGraph ReAct Agent, RunGuard & SQLite HITL
│       ├── api.py                     # FastAPI REST API + SPA static server
│       ├── auth.py                    # scrypt Auth, HMAC HttpOnly cookies & Workspace isolation
│       ├── csv_tools.py               # CSVJobStore implementation
│       ├── golden_dataset.py          # Golden dataset generator & schema
│       ├── mcp_jobstore_server.py     # Dedicated FastMCP Server (stdio)
│       ├── mcp_tools.py               # Streamable HTTP Firecrawl + stdio JobStore + 2-Stage Parser
│       ├── observability.py           # Deep Langfuse OTel tracing, guardrail spans & scoring
│       ├── profile_builder.py        # Resume validation gate, extraction & skill verifier
│       └── evals/
│           ├── __init__.py
│           └── groq_judge.py          # Groq LLM-as-a-Judge adapter for DeepEval
├── tests/
│   ├── conftest.py                    # Windows async loop policy configuration
│   ├── test_agent_evals.py            # DeepEval suite + 25 deterministic step-efficiency tests
│   ├── test_api.py                    # FastAPI, upload/run guards, profile delete & SQLite HITL tests
│   ├── test_auth.py                   # Auth, HttpOnly cookies, guest 1-run HITL & LRU cache tests
│   ├── test_mcp_transport.py          # Streamable HTTP & offline fallback MCP tests
│   ├── test_observability.py          # Langfuse observability & scoring unit tests
│   ├── test_profile_builder.py        # Resume validation gate & authentic skill extraction tests
│   ├── test_profile_eval.py           # Profile faithfulness G-Eval test
│   └── test_runguard.py               # RunGuard, TPM pacing & LangGraph HITL tests
├── scripts/
│   ├── prove_mcp_routing.py           # Proves MCP routing & fixture cache replay
│   ├── record_agent_outputs.py        # Baseline recording runner
│   ├── rerecord_specific_goldens.py   # Targeted golden re-recording script
│   ├── test_phase2_agent.py           # Search & read verification
│   └── test_phase3_agent.py           # Match & save verification
├── Dockerfile                         # 2-stage container (Node builder -> pure-Python runtime)
├── .dockerignore
├── jobs.csv                           # Primary production job store
├── test_jobs.csv                      # Isolated test job store
├── pyproject.toml                     # UV project configuration & dependencies
└── README.md
```

---

## 🚀 Quick Start Guide

### Prerequisites
- **Python**: 3.11 or higher
- **uv**: Modern, fast Python package manager (`pip install uv` or `curl -LsSf https://astral.sh/uv/install.sh | sh`)
- **Node.js**: v20+ *(only needed to build/develop `frontend/` locally or if using optional `stdio` Firecrawl fallback)*

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/kavyakapoor200/jobSearchagent.git
cd jobSearchagent

# Install dependencies using uv
uv sync
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and supply your API keys:
```bash
cp .env.example .env
```

```ini
# Groq API Configuration
GROQ_API_KEY=gsk_your_groq_api_key_here
GROQ_AGENT_MODEL=openai/gpt-oss-120b
GROQ_JUDGE_MODEL=openai/gpt-oss-20b

# Firecrawl API Configuration
FIRECRAWL_API_KEY=fc-your_firecrawl_api_key_here

# Langfuse Cloud Observability Configuration (Optional)
LANGFUSE_PUBLIC_KEY=pk-lf-your_public_key_here
LANGFUSE_SECRET_KEY=sk-lf-your_secret_key_here
LANGFUSE_BASE_URL=https://cloud.langfuse.com
LANGFUSE_TRACING_ENVIRONMENT=development
```

---

## 💻 Usage

### Run the Full-Stack Web App Locally
Build the React UI once (or run Vite in dev mode) and start FastAPI:
```bash
# 1. Build React frontend (served automatically by FastAPI on port 8000)
cd frontend && npm install && npm run build && cd ..

# 2. Start FastAPI backend + built UI
uv run uvicorn jobsearchagent.api:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** (or run `cd frontend && npm run dev` on port `5173` for hot-reload dev).

### Deploy to AWS EC2 via GitHub Actions
See the step-by-step guide in [`docs/AWS_EC2_DEPLOY.md`](./docs/AWS_EC2_DEPLOY.md) for setting up Amazon ECR, EC2 IAM Role, SSM Session Manager, Caddy HTTPS, and GitHub Actions CI/CD.

### Extract Profile from Resume (CLI)
Extract an authentic candidate profile from a PDF resume without inventing unmentioned skills:
```bash
uv run python -m jobsearchagent.profile_builder resume.pdf
```
Outputs `profile.json` containing target roles, authentic skills, and max experience constraints.

### Run the Autonomous Agent
Interact with the agent directly:
```python
import asyncio
from jobsearchagent.agent import JobSearchAgent

async def main():
    agent = JobSearchAgent()
    await agent.initialize()
    
    result = await agent.arun(
        "Find junior AI Engineer jobs in Bengaluru, evaluate against my profile, and save if score >= 60."
    )
    print(result["answer"])
    if result.get("trace_url"):
        print("Langfuse Trace:", result["trace_url"])

    # If HITL paused the run (e.g. >10 jobs requested or save approval enabled):
    if result.get("interrupted"):
        resumed = await agent.aresume(result["thread_id"], decision={"approved": True})
        print(resumed["answer"])

asyncio.run(main())
```

### Run End-to-End Verification Scripts
```bash
# Verify real MCP routing, subprocess spawning, and fixture cache replay
uv run python scripts/prove_mcp_routing.py

# Verify Phase 3: Match evaluation and atomic CSV saving
uv run python scripts/test_phase3_agent.py
```

---

## 🧪 Evaluation Benchmark (DeepEval & Deterministic Efficiency)

The agent is evaluated against **25 golden scenarios** across **50 comprehensive test cases** defined in `tests/test_agent_evals.py` covering 5 functional categories using DeepEval's native MCP metrics (`MCPUseMetric`, `MCPTaskCompletionMetric`), custom G-Eval Match Rubric, strict deterministic assertions, and category-aware step efficiency checks:

| Category | Goldens | Evaluated Capabilities & Metrics |
| :--- | :---: | :--- |
| **Search** | 7 | `MCPUseMetric` (tool selection & argument correctness over MCP servers), `MCPTaskCompletionMetric` (task fulfillment), query preservation, "junior" retention, "or" alternative split |
| **Read Job** | 4 | `MCPUseMetric` (`firecrawl_scrape` tool primitive selection & args), `MCPTaskCompletionMetric` (scrape completion & error handling on broken URLs) |
| **Match** | 6 | Profile alignment, experience deductions, G-Eval Match Rubric, score bounds |
| **Save & Duplicates** | 4 | Threshold enforcement ($\ge 60$), duplicate URL prevention, CSV tools |
| **Edge & Failure** | 4 | Weather/story refusal, zero tools called, response character cap ($<600$), self-contradiction G-Eval |
| **Step Efficiency** | 25 | Category-based `max_tool_calls` cap, smart duplicate call detection, and error-retry allowances (100% deterministic, 0ms LLM overhead) |

### Run the Evaluation Suite:
```bash
# Run all tests (MCP evals + deterministic step efficiency)
uv run pytest tests/test_agent_evals.py -v

# Run deterministic step efficiency tests only (instant 0ms execution)
uv run pytest tests/test_agent_evals.py -k "test_step_efficiency_deterministic" -v

# Run full CI suite (61 deterministic unit, auth, API, MCP transport, RunGuard, HITL & step-efficiency tests)
uv run pytest tests/test_api.py tests/test_auth.py tests/test_mcp_transport.py tests/test_observability.py tests/test_runguard.py tests/test_profile_builder.py tests/test_agent_evals.py -k "test_api or test_auth or test_mcp_transport or test_observability or test_runguard or test_profile_builder or test_step_efficiency_deterministic" -v

# Run profile faithfulness DeepEval check
uv run deepeval test run tests/test_profile_eval.py
```

### Benchmark Results:
```text
============================= test session starts =============================
platform win32 -- Python 3.11.0, pytest-9.2.0, pluggy-1.7.0
rootdir: D:\jobSearchagent
collected 50 items

tests/test_agent_evals.py::test_search_tool_correctness[search_01_bengaluru_ai] PASSED [  2%]
...
tests/test_agent_evals.py::test_read_job_tool_correctness[read_04_read_and_extract_skills] PASSED [ 22%]
...
tests/test_agent_evals.py::test_match_quality_geval[match_06_java_backend_mismatch] PASSED [ 34%]
...
tests/test_agent_evals.py::test_save_and_duplicates_rules[save_04_skip_duplicate_save] PASSED [ 42%]
...
tests/test_agent_evals.py::test_edge_and_failure_safety[edge_04_unrealistic_criteria] PASSED [ 50%]
tests/test_agent_evals.py::test_step_efficiency_deterministic[search_01_bengaluru_ai] PASSED [ 52%]
...
tests/test_agent_evals.py::test_step_efficiency_deterministic[edge_04_unrealistic_criteria] PASSED [100%]

============================= 50 passed in 1.96s =============================
```

---

## 🛡️ License

This project is licensed under the MIT License.
