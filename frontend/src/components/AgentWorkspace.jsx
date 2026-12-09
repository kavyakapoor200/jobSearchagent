import { useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Activity,
  AlertTriangle,
  Bookmark,
  BookmarkCheck,
  Briefcase,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  Loader2,
  MapPin,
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

const MARKDOWN_COMPONENTS = {
  h1: ({ children }) => <h1 className="mb-2 mt-4 text-lg font-bold text-white first:mt-0">{children}</h1>,
  h2: ({ children }) => <h2 className="mb-2 mt-4 text-base font-semibold text-white first:mt-0">{children}</h2>,
  h3: ({ children }) => <h3 className="mb-1.5 mt-3 text-sm font-semibold text-indigo-200 first:mt-0">{children}</h3>,
  p: ({ children }) => <p className="mb-2.5 text-sm leading-relaxed text-slate-200 last:mb-0">{children}</p>,
  ul: ({ children }) => <ul className="mb-3 list-disc space-y-1 pl-5 text-sm text-slate-200">{children}</ul>,
  ol: ({ children }) => <ol className="mb-3 list-decimal space-y-1.5 pl-5 text-sm text-slate-200">{children}</ol>,
  li: ({ children }) => <li className="leading-relaxed">{children}</li>,
  strong: ({ children }) => <strong className="font-semibold text-white">{children}</strong>,
  a: ({ href, children }) => (
    <a
      href={href}
      target="_blank"
      rel="noreferrer"
      className="text-indigo-400 underline decoration-indigo-500/40 underline-offset-2 hover:text-indigo-300"
    >
      {children}
    </a>
  ),
  code: ({ children }) => (
    <code className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-xs text-indigo-200">{children}</code>
  ),
  table: ({ children }) => (
    <div className="my-3 overflow-x-auto rounded-xl border border-slate-800">
      <table className="w-full border-collapse text-left text-xs text-slate-200">{children}</table>
    </div>
  ),
  thead: ({ children }) => <thead className="bg-slate-950/90 text-slate-300">{children}</thead>,
  th: ({ children }) => <th className="border-b border-slate-800 px-3 py-2 font-semibold">{children}</th>,
  td: ({ children }) => <td className="border-b border-slate-800/70 px-3 py-2 align-top">{children}</td>,
};

function extractIntroText(answer) {
  if (!answer) return "";
  const lines = answer.split("\n");
  const intro = [];
  for (const line of lines) {
    const trimmed = line.trim();
    if (/^(?:#{1,4}\s*)?\d+\.\s+/.test(trimmed) || (trimmed.startsWith("|") && trimmed.endsWith("|"))) {
      break;
    }
    intro.push(line);
  }
  return intro.join("\n").trim();
}

function getScoreBadgeClass(score) {
  if (score === null || score === undefined) {
    return "border-slate-700 bg-slate-800/70 text-slate-300";
  }
  const num = Number(score);
  if (num >= 80) return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
  if (num >= 60) return "border-amber-500/40 bg-amber-500/15 text-amber-300";
  return "border-rose-500/40 bg-rose-500/15 text-rose-300";
}

export default function AgentWorkspace({
  onJobsUpdated,
  savedJobs = [],
  profileExists = true,
  onGoToProfile,
  authState = null,
  onGuestUpdated,
  onSwitchToAuth,
}) {
  const [question, setQuestion] = useState("");
  const [targetJobs, setTargetJobs] = useState("");
  const [autoSave, setAutoSave] = useState(true);
  const [requireSaveApproval, setRequireSaveApproval] = useState(false);
  const [loading, setLoading] = useState(false);
  const [resuming, setResuming] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [savingUrls, setSavingUrls] = useState({});
  const [justSavedUrls, setJustSavedUrls] = useState({});
  const [showRawText, setShowRawText] = useState(false);
  const [showTelemetry, setShowTelemetry] = useState(false);

  const savedUrlSet = useMemo(() => {
    const set = new Set();
    for (const j of savedJobs) {
      if (j?.url) set.add(j.url.trim());
    }
    return set;
  }, [savedJobs]);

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
    setShowRawText(false);
    try {
      const payload = {
        question: question.trim(),
        require_save_approval: requireSaveApproval,
        include_csv_tools: true,
        auto_save: autoSave,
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

  const handleSaveJobCard = async (job) => {
    const cleanUrl = (job.url || "").trim();
    if (!cleanUrl || savingUrls[cleanUrl]) return;

    setSavingUrls((prev) => ({ ...prev, [cleanUrl]: true }));
    setError("");
    try {
      await api.saveJob({
        url: cleanUrl,
        title: job.title || "Untitled Role",
        company: job.company || "Unknown",
        location: job.location || "Remote",
        match_score: job.match_score ?? 0,
        matched_skills: job.matched_skills || [],
        missing_skills: job.missing_skills || [],
        reason: job.reason || "",
      });
      setJustSavedUrls((prev) => ({ ...prev, [cleanUrl]: true }));
      if (onJobsUpdated) await onJobsUpdated();
    } catch (err) {
      setError(err.message || "Could not save job.");
    } finally {
      setSavingUrls((prev) => ({ ...prev, [cleanUrl]: false }));
    }
  };

  const structuredJobs = result?.jobs || [];
  const introText = result ? extractIntroText(result.answer) : "";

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
                checked={autoSave}
                onChange={(e) => setAutoSave(e.target.checked)}
                className="h-4 w-4 rounded border-slate-700 bg-slate-950 text-indigo-500 focus:ring-indigo-500"
              />
              <span>Auto-save matches (≥ 60%)</span>
            </label>

            <label
              title="Pause and ask for your confirmation before adding qualifying roles to Saved Jobs"
              className="flex cursor-pointer items-center gap-2 text-xs text-slate-300"
            >
              <input
                type="checkbox"
                checked={requireSaveApproval}
                onChange={(e) => setRequireSaveApproval(e.target.checked)}
                className="h-4 w-4 rounded border-slate-700 bg-slate-950 text-indigo-500 focus:ring-indigo-500"
              />
              <span>Ask me before saving jobs</span>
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

      {/* Full-Width Clean Results Panel */}
      {result && (
        <div className="space-y-4">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
            {/* Result Header */}
            <div className="mb-5 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3.5">
              <div className="flex items-center gap-2.5">
                <Activity className="h-5 w-5 text-emerald-400" />
                <h3 className="font-semibold text-white">Agent Output</h3>
                {structuredJobs.length > 0 && (
                  <span className="inline-flex items-center gap-1 rounded-full border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-0.5 text-xs font-medium text-indigo-300">
                    <Briefcase className="h-3 w-3" />
                    {structuredJobs.length} {structuredJobs.length === 1 ? "Role" : "Roles"}
                  </span>
                )}
              </div>

              <div className="flex items-center gap-2">
                {structuredJobs.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setShowRawText((v) => !v)}
                    className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-300 transition hover:border-slate-500 hover:text-white"
                  >
                    {showRawText ? "Show Job Cards" : "View Markdown"}
                  </button>
                )}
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
            </div>

            {/* Structured Job Cards View vs Clean Markdown View */}
            {structuredJobs.length > 0 && !showRawText ? (
              <div className="space-y-4">
                {introText && (
                  <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 px-4 py-3">
                    <ReactMarkdown remarkPlugins={[remarkGfm]} components={MARKDOWN_COMPONENTS}>
                      {introText}
                    </ReactMarkdown>
                  </div>
                )}

                <div className="grid gap-4">
                  {structuredJobs.map((job, idx) => {
                    const rawUrl = (job.url || "").trim();
                    const cleanUrl = /^https?:\/\//i.test(rawUrl) ? rawUrl : "";
                    const isSaved = Boolean(cleanUrl && (savedUrlSet.has(cleanUrl) || justSavedUrls[cleanUrl]));
                    const isSaving = Boolean(cleanUrl && savingUrls[cleanUrl]);
                    const hasScore = job.match_score !== null && job.match_score !== undefined;

                    return (
                      <div
                        key={`${cleanUrl || job.title}-${idx}`}
                        className="rounded-2xl border border-slate-800 bg-slate-950/70 p-5 transition hover:border-slate-700"
                      >
                        <div className="flex flex-wrap items-start justify-between gap-3">
                          <div className="min-w-0 flex-1">
                            <div className="flex flex-wrap items-center gap-2.5">
                              <h4 className="text-base font-semibold text-white">
                                {job.title || "Untitled Role"}
                              </h4>
                              {hasScore && (
                                <span
                                  className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${getScoreBadgeClass(
                                    job.match_score
                                  )}`}
                                >
                                  {job.match_score}% Fit
                                </span>
                              )}
                            </div>

                            <div className="mt-1.5 flex flex-wrap items-center gap-3 text-xs text-slate-400">
                              {job.company && (
                                <span className="font-medium text-slate-200">{job.company}</span>
                              )}
                              {job.location && (
                                <span className="inline-flex items-center gap-1">
                                  <MapPin className="h-3.5 w-3.5 text-slate-500" />
                                  {job.location}
                                </span>
                              )}
                              {job.experience && (
                                <span
                                  title="Required Experience"
                                  className="inline-flex items-center gap-1"
                                >
                                  <Briefcase className="h-3.5 w-3.5 text-slate-500" />
                                  Exp: {job.experience}
                                </span>
                              )}
                            </div>
                          </div>

                          {/* Card Actions: Apply + 1-Click Save */}
                          <div className="flex shrink-0 items-center gap-2">
                            {cleanUrl && (
                              <a
                                href={cleanUrl}
                                target="_blank"
                                rel="noreferrer"
                                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:border-indigo-500/60 hover:text-white"
                              >
                                Apply
                                <ExternalLink className="h-3.5 w-3.5" />
                              </a>
                            )}
                            {cleanUrl && (
                              <button
                                type="button"
                                disabled={isSaved || isSaving}
                                onClick={() => handleSaveJobCard(job)}
                                className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold transition ${isSaved
                                  ? "border border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                                  : "bg-indigo-600 text-white hover:bg-indigo-500 disabled:opacity-60"
                                  }`}
                              >
                                {isSaving ? (
                                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                                ) : isSaved ? (
                                  <BookmarkCheck className="h-3.5 w-3.5" />
                                ) : (
                                  <Bookmark className="h-3.5 w-3.5" />
                                )}
                                {isSaved ? "Saved ✓" : "Save to Shortlist"}
                              </button>
                            )}
                          </div>
                        </div>

                        {job.reason && (
                          <p className="mt-3 text-sm leading-relaxed text-slate-300">{job.reason}</p>
                        )}

                        {(job.matched_skills?.length > 0 || job.missing_skills?.length > 0) && (
                          <div className="mt-3.5 flex flex-wrap gap-1.5 border-t border-slate-800/80 pt-3">
                            {(job.matched_skills || []).map((skill, sIdx) => (
                              <span
                                key={`m-${sIdx}`}
                                className="rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-300"
                              >
                                ✓ {skill}
                              </span>
                            ))}
                            {(job.missing_skills || []).map((skill, sIdx) => (
                              <span
                                key={`g-${sIdx}`}
                                className="rounded-md border border-rose-500/25 bg-rose-500/10 px-2 py-0.5 text-[11px] font-medium text-rose-300"
                              >
                                Missing: {skill}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            ) : (
              <div className="max-w-none">
                <ReactMarkdown remarkPlugins={[remarkGfm]} components={MARKDOWN_COMPONENTS}>
                  {result.answer || "Run paused before producing final answer."}
                </ReactMarkdown>
              </div>
            )}
          </div>

          {/* Collapsible Guardrails & Telemetry Drawer (clean for users, 1-click for demos) */}
          <div className="rounded-2xl border border-slate-800/90 bg-slate-900/50">
            <button
              type="button"
              onClick={() => setShowTelemetry((v) => !v)}
              className="flex w-full items-center justify-between px-5 py-3 text-left text-xs text-slate-400 transition hover:text-slate-200"
            >
              <div className="flex flex-wrap items-center gap-2.5">
                <ShieldCheck className="h-4 w-4 text-emerald-400" />
                <span className="font-medium text-slate-300">Guardrails & Debug Telemetry</span>
                {result.guardrail && (
                  <span className="font-mono text-[11px] text-slate-400">
                    • {result.guardrail.target_jobs}/{result.guardrail.requested_jobs} Jobs
                    • {result.guardrail.max_steps} Max Steps
                    • {result.tool_calls?.length || 0} Tool Calls
                  </span>
                )}
              </div>
              {showTelemetry ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
            </button>

            {showTelemetry && (
              <div className="space-y-4 border-t border-slate-800 p-5">
                {result.guardrail && (
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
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

                <div>
                  <div className="mb-2.5 flex items-center gap-2 text-xs font-semibold text-slate-300">
                    <Terminal className="h-3.5 w-3.5 text-purple-400" />
                    MCP Tool Calls ({result.tool_calls?.length || 0})
                  </div>
                  {!result.tool_calls?.length ? (
                    <p className="text-xs text-slate-500">
                      No external MCP tool calls executed in this turn.
                    </p>
                  ) : (
                    <div className="max-h-72 space-y-2.5 overflow-y-auto pr-1">
                      {result.tool_calls.map((tc, i) => (
                        <div
                          key={tc.id || i}
                          className="rounded-xl border border-slate-800 bg-slate-950/70 p-3"
                        >
                          <span className="rounded bg-purple-500/15 px-2 py-0.5 font-mono text-xs font-medium text-purple-300">
                            {i + 1}. {tc.tool}
                          </span>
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
