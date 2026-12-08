"""Unit tests for deep Langfuse Cloud observability integration."""

from __future__ import annotations

from unittest.mock import MagicMock

from jobsearchagent.agent import JobSearchAgent
from jobsearchagent.observability import (
    build_langfuse_metadata,
    create_langfuse_handler,
    get_langfuse_client,
    is_langfuse_configured,
    observe_span,
    record_guardrail_event,
    record_run_scores,
)


def test_is_langfuse_configured_rejects_placeholders(monkeypatch):
    """Ensure template placeholders or missing keys safely disable Langfuse."""
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    assert is_langfuse_configured() is False
    assert get_langfuse_client() is None
    assert create_langfuse_handler() is None

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-your_public_key_here")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-your_secret_key_here")
    assert is_langfuse_configured() is False


def test_is_langfuse_configured_with_real_looking_keys_and_disable_flag(monkeypatch):
    """Ensure real-format keys enable configuration unless LANGFUSE_TRACING_ENABLED=false."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-1234567890abcdef")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-1234567890abcdef")
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")
    assert is_langfuse_configured() is True

    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    assert is_langfuse_configured() is False


def test_build_langfuse_metadata_fields():
    """Verify LangGraph session_id, trace_name, user_id, and tags map to Langfuse keys."""
    meta = build_langfuse_metadata(
        thread_id="run-abc123",
        user_id="kavya",
        trace_name="job-search-agent",
        tags=["run", "csv"],
        extra_metadata={"target_jobs": 5},
    )
    assert meta["langfuse_session_id"] == "run-abc123"
    assert meta["langfuse_user_id"] == "kavya"
    assert meta["langfuse_trace_name"] == "job-search-agent"
    assert meta["thread_id"] == "run-abc123"
    assert set(["jobsearchagent", "langgraph", "mcp", "run", "csv"]).issubset(set(meta["langfuse_tags"]))
    assert meta["target_jobs"] == 5


def test_noop_observability_when_unconfigured(monkeypatch):
    """Verify observe_span, guardrail events, and scoring gracefully no-op without credentials."""
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    with observe_span("test-span", as_type="span", input_data={"x": 1}) as span:
        assert span is None

    # Should not raise
    record_guardrail_event("runguard.tpm_pacing", input_data={"tpm": 7200})
    record_run_scores(
        trace_id="trace-123",
        session_id="run-123",
        tool_calls_count=2,
        dedup_hits=1,
        tpm_cooldowns=0,
        interrupted=False,
        budget_exceeded=False,
        requested_jobs=1,
        capped_jobs=1,
    )


def test_record_run_scores_and_guardrail_events_with_mock_client(monkeypatch):
    """Verify deep guardrail observations and runtime scores emit expected payloads to Langfuse client."""
    mock_client = MagicMock()
    mock_obs_cm = MagicMock()
    mock_obs_cm.__enter__ = MagicMock(return_value=MagicMock())
    mock_obs_cm.__exit__ = MagicMock(return_value=False)
    mock_client.start_as_current_observation.return_value = mock_obs_cm

    monkeypatch.setattr("jobsearchagent.observability.get_langfuse_client", lambda: mock_client)

    record_guardrail_event(
        "runguard.deduplication_hit",
        input_data={"tool": "firecrawl_scrape"},
        output_data={"cached": True},
    )
    mock_client.start_as_current_observation.assert_called_once()
    call_kwargs = mock_client.start_as_current_observation.call_args.kwargs
    assert call_kwargs["as_type"] == "guardrail"
    assert call_kwargs["name"] == "runguard.deduplication_hit"

    record_run_scores(
        trace_id="trace-xyz",
        session_id="thread-xyz",
        tool_calls_count=4,
        dedup_hits=2,
        tpm_cooldowns=1,
        interrupted=True,
        budget_exceeded=False,
        requested_jobs=25,
        capped_jobs=10,
    )

    score_calls = {c.kwargs["name"]: c.kwargs for c in mock_client.create_score.call_args_list}
    assert score_calls["tool_calls_count"]["value"] == 4.0
    assert "session_id" not in score_calls["tool_calls_count"]
    assert score_calls["dedup_cache_hits"]["value"] == 2.0
    assert score_calls["tpm_cooldown_count"]["value"] == 1.0
    assert score_calls["hitl_interrupted"]["value"] == 1.0
    assert score_calls["hitl_interrupted"]["data_type"] == "BOOLEAN"
    assert score_calls["run_status"]["value"] == "interrupted_hitl"
    assert score_calls["run_status"]["data_type"] == "CATEGORICAL"


def test_agent_build_run_config_includes_langfuse_callback_when_configured(monkeypatch):
    """Verify JobSearchAgent attaches reused Langfuse CallbackHandler and deep metadata."""
    mock_handler = MagicMock()
    monkeypatch.setattr("jobsearchagent.agent.create_langfuse_handler", lambda: mock_handler)

    agent = JobSearchAgent(target_jobs=5, user_id="kavya-test")
    config, handler = agent._build_run_config(
        active_thread_id="thread-555",
        steps_budget=12,
        trace_name="job-search-agent",
        tags=["run"],
    )
    assert handler is mock_handler
    assert config["callbacks"] == [mock_handler]
    assert config["configurable"]["thread_id"] == "thread-555"
    assert config["recursion_limit"] == 38
    assert config["metadata"]["langfuse_session_id"] == "thread-555"
    assert config["metadata"]["langfuse_user_id"] == "kavya-test"
    assert config["metadata"]["capped_jobs"] == 5

    # Reused handler across resume so Langfuse links paused & resumed traces
    config_resume, handler_resume = agent._build_run_config(
        active_thread_id="thread-555",
        trace_name="job-search-agent:resume",
        tags=["hitl-resume"],
    )
    assert handler_resume is mock_handler
    assert config_resume["metadata"]["langfuse_trace_name"] == "job-search-agent:resume"
