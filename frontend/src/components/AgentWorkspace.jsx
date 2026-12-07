import { useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ExternalLink,
  Loader2,
  PauseCircle,
  Play,
  ShieldCheck,
  Sparkles,
  Terminal,
  XCircle,
} from "lucide-react";
import { api } from "../api";

const PRESET_PROMPTS = [
  "Find a junior AI Engineer role in Bengaluru, scrape its requirements, match against my profile, and save if score >= 60.",
  "Search for Remote LLM Engineer or RAG Engineer openings and summarize top matches.",
  "Find 15 AI Engineer jobs in India, evaluate fit, and save qualifying roles.",
  "Check my currently saved jobs and summarize what is shortlisted.",
];

export default function AgentWorkspace({
  onJobsUpdated,
  profileExists = true,
  onGoToProfile,
  authState = null,
  onGuestUpdated,
  onSwitchToAuth,
}) {
  const [question, setQuestion] = useState(PRESET_PROMPTS[0]);
  const [targetJobs, setTargetJobs] = useState("");
  const [requireSaveApproval, setRequireSaveApproval] = useState(false);
  const [loading, setLoading] = useState(false);
  const [resuming, setResuming] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  const isGuest = authState?.mode === "guest";
  const guestExhausted =
    isGuest &&
    (authState?.guest?.runs_used ?? 0) >= (authState?.guest?.runs_limit ?? 1) &&
    !result?.interrupted &&
    !authState?.guest?.has_active_hitl;

  const handleRun = async (e) => {
    e.preventDefault();
    if (!question.trim()) return;
    if (guestExhausted) {
      setError("Demo run complete — create an account or sign in to continue.");
      return;
    }
    if (!profileExists) {
      setError("Upload your resume first.");
      return;
    }

    setLoading(true);
    setError("");
    try {
      const payload = {
        question: question.trim(),
        require_save_approval: requireSaveApproval,
        include_csv_tools: true,
      };
      if (targetJobs && Number(targetJobs) > 0) {
        payload.target_jobs = Number(targetJobs);
      }
      const res = await api.runAgent(payload);
      setResult(res);
      if (res.guest && onGuestUpdated) onGuestUpdated(res.guest);
      if (onJobsUpdated) onJobsUpdated();
    } catch (err) {
      setError(err.message || "Agent execution failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleResume = async (approved) => {
    if (!result?.thread_id) return;
    setResuming(true);
    setError("");
    try {
      const res = await api.resumeAgent({
        thread_id: result.thread_id,
        approved,
      });
      setResult(res);
      if (res.guest && onGuestUpdated) onGuestUpdated(res.guest);
      if (onJobsUpdated) onJobsUpdated();
    } catch (err) {
      setError(err.message || "Failed to resume paused execution.");
    } finally {
      setResuming(false);
    }
  };

  return (
    <div className="space-y-6">
      {guestExhausted && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-indigo-500/40 bg-indigo-500/10 px-4 py-3 text-sm text-indigo-100">
          <div className="flex items-center gap-2.5">
            <Sparkles className="h-4 w-4 shrink-0 text-indigo-400" />
            <span>
              Demo run complete — create an account or sign in to save your profile, shortlist jobs, and keep searching.
            </span>
          </div>
          {onSwitchToAuth && (
            <button
              type="button"
              onClick={onSwitchToAuth}
              className="rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-indigo-500"
            >
              Sign Up / Sign In →
            </button>
          )}
        </div>
      )}

      {!guestExhausted && !profileExists && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm text-amber-200">
          <div className="flex items-center gap-2.5">
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
            <span>Upload your resume first to personalize search & matching.</span>
          </div>
          {onGoToProfile && (
            <button
              type="button"
              onClick={onGoToProfile}
              className="rounded-lg bg-amber-500/20 px-3 py-1.5 text-xs font-semibold text-amber-100 transition hover:bg-amber-500/30"
            >
              Upload Resume →
            </button>
          )}
        </div>
      )}

      {/* Query Builder Card */}
      <form
        onSubmit={handleRun}
        className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 shadow-xl"
      >
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sparkles className="h-5 w-5 text-indigo-400" />
            <h2 className="text-lg font-semibold text-white">
              Autonomous Agent Workspace
            </h2>
          </div>
          <span className="rounded-full border border-indigo-500/30 bg-indigo-500/10 px-3 py-1 text-xs font-medium text-indigo-300">
            LangGraph + RunGuard + MCP
          </span>
        </div>

        <textarea
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          rows={3}
          placeholder="Ask the agent to search jobs, scrape a URL, match against your profile, or save to CSV..."
          className="w-full rounded-xl border border-slate-700 bg-slate-950/80 p-3.5 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
        />

        {/* Quick Prompts */}
        <div className="mt-3 flex flex-wrap gap-2">
          {PRESET_PROMPTS.map((preset, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => setQuestion(preset)}
              className="rounded-lg border border-slate-800 bg-slate-950/60 px-2.5 py-1.5 text-left text-xs text-slate-400 transition hover:border-slate-600 hover:text-slate-200"
            >
              {preset.length > 58 ? preset.slice(0, 58) + "..." : preset}
            </button>
          ))}
        </div>

        {/* Guardrail Controls + Submit */}
        <div className="mt-5 flex flex-wrap items-center justify-between gap-4 border-t border-slate-800 pt-4">
          <div className="flex flex-wrap items-center gap-5">
            <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={requireSaveApproval}
                onChange={(e) => setRequireSaveApproval(e.target.checked)}
                className="h-4 w-4 rounded border-slate-700 bg-slate-950 text-indigo-500 focus:ring-indigo-500"
              />
              <span>Require HITL approval before saving CSV</span>
            </label>

            <div className="flex items-center gap-2 text-xs text-slate-300">
              <span>Target Jobs:</span>
              <input
                type="number"
                min="1"
                max="100"
                value={targetJobs}
                onChange={(e) => setTargetJobs(e.target.value)}
                placeholder="Auto"
                className="w-20 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={loading || resuming || guestExhausted || !question.trim()}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-600/20 transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Running Agent...
              </>
            ) : (
              <>
                <Play className="h-4 w-4" />
                Run Agent
              </>
            )}
          </button>
        </div>
      </form>

      {/* Error Alert */}
      {error && (
        <div className="flex items-start gap-3 rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
          <div>{error}</div>
        </div>
      )}

      {/* Native LangGraph HITL Interrupt Modal / Banner */}
      {result?.interrupted && (
        <div className="rounded-2xl border border-amber-500/50 bg-amber-500/10 p-5 shadow-lg">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="flex items-start gap-3">
              <PauseCircle className="mt-0.5 h-6 w-6 shrink-0 text-amber-400" />
              <div>
                <h3 className="text-base font-semibold text-amber-200">
                  Human-in-the-Loop Approval Required (LangGraph Paused)
                </h3>
                <p className="mt-1 text-sm text-amber-100/90">
                  {result.interrupt_data?.prompt ||
                    "Agent paused execution awaiting your confirmation."}
                </p>
                <div className="mt-2 flex flex-wrap gap-2 text-xs text-amber-200/80">
                  <span className="rounded bg-amber-950/60 px-2 py-0.5 font-mono">
                    thread_id: {result.thread_id}
                  </span>
                  {result.interrupt_data?.action && (
                    <span className="rounded bg-amber-950/60 px-2 py-0.5 font-mono">
                      action: {result.interrupt_data.action}
                    </span>
                  )}
                </div>
              </div>
            </div>

            <div className="flex items-center gap-3">
              <button
                type="button"
                disabled={resuming}
                onClick={() => handleResume(false)}
                className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-500/15 px-4 py-2 text-sm font-medium text-rose-200 transition hover:bg-rose-500/25 disabled:opacity-50"
              >
                <XCircle className="h-4 w-4" />
                Reject
              </button>
              <button
                type="button"
                disabled={resuming}
                onClick={() => handleResume(true)}
                className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-sm font-semibold text-white transition hover:bg-emerald-500 disabled:opacity-50"
              >
                {resuming ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <CheckCircle2 className="h-4 w-4" />
                )}
                Approve & Resume
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Results & Observability Panel */}
      {result && (
        <div className="grid gap-6 lg:grid-cols-3">
          {/* Answer + Guardrail Metrics */}
          <div className="space-y-4 lg:col-span-2">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
                <div className="flex items-center gap-2">
                  <Activity className="h-5 w-5 text-emerald-400" />
                  <h3 className="font-semibold text-white">Agent Output</h3>
                </div>
                {result.trace_url && (
                  <a
                    href={result.trace_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-300 transition hover:bg-cyan-500/20"
                  >
                    View Trace in Langfuse
                    <ExternalLink className="h-3.5 w-3.5" />
                  </a>
                )}
              </div>

              <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-200">
                {result.answer || "Run paused before producing final answer."}
              </div>

              {/* RunGuard Metrics Strip */}
              {result.guardrail && (
                <div className="mt-6 grid grid-cols-2 gap-3 border-t border-slate-800 pt-4 sm:grid-cols-4">
                  <MetricBox
                    label="Capped / Req Jobs"
                    value={`${result.guardrail.target_jobs} / ${result.guardrail.requested_jobs}`}
                  />
                  <MetricBox
                    label="Dynamic Max Steps"
                    value={result.guardrail.max_steps}
                  />
                  <MetricBox
                    label="Dedup Cache Hits"
                    value={result.guardrail.dedup_hits ?? 0}
                  />
                  <MetricBox
                    label="TPM Cooldowns"
                    value={result.guardrail.tpm_cooldowns ?? 0}
                  />
                </div>
              )}
            </div>
          </div>

          {/* Tool Calls Timeline */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
            <div className="mb-4 flex items-center justify-between border-b border-slate-800 pb-3">
              <div className="flex items-center gap-2">
                <Terminal className="h-4 w-4 text-purple-400" />
                <h3 className="text-sm font-semibold text-white">
                  MCP Tool Calls ({result.tool_calls?.length || 0})
                </h3>
              </div>
              <ShieldCheck className="h-4 w-4 text-emerald-400" />
            </div>

            {!result.tool_calls?.length ? (
              <p className="text-xs text-slate-500">
                No external MCP tool calls executed in this turn.
              </p>
            ) : (
              <div className="space-y-3 max-h-[420px] overflow-y-auto pr-1">
                {result.tool_calls.map((tc, i) => (
                  <div
                    key={tc.id || i}
                    className="rounded-xl border border-slate-800 bg-slate-950/70 p-3"
                  >
                    <div className="flex items-center justify-between">
                      <span className="rounded bg-purple-500/15 px-2 py-0.5 font-mono text-xs font-medium text-purple-300">
                        {i + 1}. {tc.tool}
                      </span>
                    </div>
                    <pre className="mt-2 overflow-x-auto text-[11px] text-slate-400">
                      {JSON.stringify(tc.args, null, 2)}
                    </pre>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

function MetricBox({ label, value }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2">
      <div className="text-[11px] text-slate-400">{label}</div>
      <div className="mt-0.5 font-mono text-sm font-semibold text-slate-100">
        {value}
      </div>
    </div>
  );
}
