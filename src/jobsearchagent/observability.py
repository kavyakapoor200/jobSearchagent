"""Deep Langfuse Cloud Observability for JobSearchAgent.

Provides OpenTelemetry-backed tracing, guardrail spans, Stage 2 parser telemetry,
HITL pause/resume session correlation, and automated trace scoring.
Gracefully no-ops when LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are unset or placeholders.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

logger = logging.getLogger("jobsearchagent.observability")

_PLACEHOLDER_PREFIXES = ("pk-lf-your_", "sk-lf-your_", "your_")


def _is_valid_key(value: Optional[str]) -> bool:
    """Return True if an API key is present and not a template placeholder."""
    if not value:
        return False
    stripped = value.strip()
    if not stripped:
        return False
    return not any(stripped.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


def is_langfuse_configured() -> bool:
    """Check whether valid Langfuse credentials are configured in the environment."""
    if os.getenv("LANGFUSE_TRACING_ENABLED", "true").strip().lower() == "false":
        return False
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    return _is_valid_key(public_key) and _is_valid_key(secret_key)


def _sync_base_url_env() -> str:
    """Ensure LANGFUSE_BASE_URL is populated, falling back to LANGFUSE_HOST or Cloud URL."""
    base_url = os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST") or "https://cloud.langfuse.com"
    if not os.getenv("LANGFUSE_BASE_URL"):
        os.environ["LANGFUSE_BASE_URL"] = base_url
    return base_url


def get_langfuse_client() -> Optional[Any]:
    """Return the singleton Langfuse client if configured, else None."""
    if not is_langfuse_configured():
        return None
    try:
        _sync_base_url_env()
        from langfuse import get_client

        return get_client()
    except Exception as exc:
        logger.debug("Langfuse client initialization skipped: %s", exc)
        return None


def create_langfuse_handler(trace_context: Optional[Dict[str, str]] = None) -> Optional[Any]:
    """Create a Langfuse LangChain CallbackHandler when credentials are configured."""
    if not is_langfuse_configured():
        return None
    try:
        _sync_base_url_env()
        from langfuse.langchain import CallbackHandler

        return CallbackHandler(trace_context=trace_context)  # type: ignore[arg-type]
    except Exception as exc:
        logger.warning("Failed to initialize Langfuse CallbackHandler: %s", exc)
        return None


def build_langfuse_metadata(
    *,
    thread_id: str,
    user_id: Optional[str] = None,
    trace_name: str = "job-search-agent",
    tags: Optional[List[str]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build LangChain config metadata understood by Langfuse CallbackHandler."""
    merged_tags = ["jobsearchagent", "langgraph", "mcp"]
    if tags:
        for t in tags:
            if t not in merged_tags:
                merged_tags.append(t)

    meta: Dict[str, Any] = {
        "langfuse_session_id": thread_id,
        "langfuse_trace_name": trace_name,
        "langfuse_tags": merged_tags,
        "thread_id": thread_id,
    }
    if user_id:
        meta["langfuse_user_id"] = user_id
    if extra_metadata:
        meta.update(extra_metadata)
    return meta


@contextmanager
def observe_span(
    name: str,
    *,
    as_type: str = "span",
    input_data: Any = None,
    metadata: Optional[Dict[str, Any]] = None,
    model: Optional[str] = None,
) -> Iterator[Optional[Any]]:
    """Open a nested Langfuse observation span if configured, otherwise yield None."""
    client = get_langfuse_client()
    if client is None:
        yield None
        return

    kwargs: Dict[str, Any] = {
        "name": name,
        "as_type": as_type,
        "input": input_data,
        "metadata": metadata or {},
    }
    if model and as_type in ("generation", "embedding"):
        kwargs["model"] = model

    try:
        with client.start_as_current_observation(**kwargs) as obs:
            yield obs
    except Exception as exc:
        logger.debug("Langfuse span '%s' skipped due to error: %s", name, exc)
        yield None


def record_guardrail_event(
    name: str,
    *,
    input_data: Any = None,
    output_data: Any = None,
    metadata: Optional[Dict[str, Any]] = None,
    level: str = "DEFAULT",
    status_message: Optional[str] = None,
) -> None:
    """Record a RunGuard guardrail observation inside the active OpenTelemetry trace."""
    client = get_langfuse_client()
    if client is None:
        return

    try:
        with client.start_as_current_observation(
            name=name,
            as_type="guardrail",
            input=input_data,
            output=output_data,
            metadata=metadata or {},
            level=level,
            status_message=status_message,
        ):
            pass
    except Exception as exc:
        logger.debug("Langfuse guardrail event '%s' skipped: %s", name, exc)


def record_run_scores(
    *,
    trace_id: Optional[str],
    session_id: Optional[str],
    tool_calls_count: int,
    dedup_hits: int,
    tpm_cooldowns: int,
    interrupted: bool,
    budget_exceeded: bool,
    requested_jobs: int,
    capped_jobs: int,
) -> None:
    """Attach structured runtime metrics as Langfuse Scores onto the trace."""
    if not trace_id:
        return
    client = get_langfuse_client()
    if client is None:
        return

    if budget_exceeded:
        run_status = "budget_exceeded"
    elif interrupted:
        run_status = "interrupted_hitl"
    else:
        run_status = "completed"

    numeric_scores = [
        ("tool_calls_count", float(tool_calls_count), "Total MCP/CSV tool invocations in trace"),
        ("dedup_cache_hits", float(dedup_hits), "Duplicate tool calls blocked by RunGuard"),
        ("tpm_cooldown_count", float(tpm_cooldowns), "Proactive Groq TPM pacing cooldowns triggered"),
        ("requested_jobs", float(requested_jobs), "Parsed target jobs count from user query"),
        ("capped_jobs", float(capped_jobs), "Effective batch cap applied by RunGuard"),
    ]
    boolean_scores = [
        ("hitl_interrupted", 1.0 if interrupted else 0.0, "Whether LangGraph HITL interrupt() paused execution"),
        ("budget_exceeded", 1.0 if budget_exceeded else 0.0, "Whether dynamic step recursion ceiling was hit"),
    ]

    try:
        for score_name, val, comment in numeric_scores:
            client.create_score(
                name=score_name,
                value=val,
                trace_id=trace_id,
                data_type="NUMERIC",
                comment=comment,
            )
        for score_name, val, comment in boolean_scores:
            client.create_score(
                name=score_name,
                value=val,
                trace_id=trace_id,
                data_type="BOOLEAN",
                comment=comment,
            )
        client.create_score(
            name="run_status",
            value=run_status,
            trace_id=trace_id,
            data_type="CATEGORICAL",
            comment="Final execution status of JobSearchAgent run",
        )
    except Exception as exc:
        logger.debug("Failed to record Langfuse scores for trace %s: %s", trace_id, exc)


def resolve_trace_url(trace_id: Optional[str]) -> Optional[str]:
    """Resolve the clickable Langfuse Cloud/Self-hosted trace URL if available."""
    if not trace_id:
        return None
    client = get_langfuse_client()
    if client is None:
        return None
    try:
        return client.get_trace_url(trace_id=trace_id)
    except Exception:
        base_url = _sync_base_url_env().rstrip("/")
        return f"{base_url}/trace/{trace_id}"


def flush_langfuse() -> None:
    """Flush queued OpenTelemetry spans and scores to Langfuse."""
    client = get_langfuse_client()
    if client is None:
        return
    try:
        client.flush()
    except Exception as exc:
        logger.debug("Langfuse flush skipped: %s", exc)
