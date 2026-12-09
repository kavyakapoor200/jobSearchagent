# ==============================================================================
# Stage 1: Build React (Vite + Tailwind) Static Bundle
# ==============================================================================
FROM node:20-alpine AS frontend-builder

WORKDIR /app/frontend
COPY frontend/package.json ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ==============================================================================
# Stage 2: Pure-Python Runtime (FastAPI + LangGraph + FastMCP + Built UI)
# Firecrawl MCP uses Streamable HTTP (no Node.js required in runtime image!)
# ==============================================================================
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    JOB_CSV_PATH=/app/state/jobs.csv \
    JOB_PROFILE_PATH=/app/state/profile.json \
    JOB_CHECKPOINT_PATH=/app/state/checkpoints.db

WORKDIR /app

# Install uv for fast, reproducible dependency installation
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Copy dependency definitions first for Docker layer caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

# Copy backend source, cached fixtures, and built React dist
COPY src ./src
COPY data ./data
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

RUN uv sync --frozen --no-dev --no-cache && mkdir -p /app/state

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"

CMD ["uv", "run", "--no-dev", "uvicorn", "jobsearchagent.api:app", "--host", "0.0.0.0", "--port", "8000"]
