import { useMemo, useState } from "react";
import {
  Briefcase,
  Download,
  ExternalLink,
  MapPin,
  RefreshCw,
  Search,
  Trash2,
} from "lucide-react";
import { api } from "../api";

export default function SavedJobsView({ jobsData, loading, onRefresh }) {
  const [filterText, setFilterText] = useState("");
  const [deletingUrl, setDeletingUrl] = useState("");
  const jobs = jobsData?.jobs || [];

  const handleDelete = async (url) => {
    if (!url || deletingUrl) return;
    setDeletingUrl(url);
    try {
      await api.deleteJob(url);
      if (onRefresh) await onRefresh();
    } catch {
      // keep existing state on transient errors
    } finally {
      setDeletingUrl("");
    }
  };

  const filteredJobs = useMemo(() => {
    const q = filterText.trim().toLowerCase();
    if (!q) return jobs;
    return jobs.filter((job) =>
      [job.title, job.company, job.location, job.matched_skills, job.reason]
        .join(" ")
        .toLowerCase()
        .includes(q)
    );
  }, [jobs, filterText]);

  const scoreBadgeClass = (scoreRaw) => {
    const score = Number(scoreRaw) || 0;
    if (score >= 80)
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
    if (score >= 60)
      return "border-amber-500/40 bg-amber-500/15 text-amber-300";
    return "border-rose-500/40 bg-rose-500/15 text-rose-300";
  };

  return (
    <div className="space-y-6">
      {/* Header & Controls */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
        <div className="flex items-center gap-6">
          <div>
            <div className="text-xs text-slate-400">Shortlisted Jobs</div>
            <div className="text-2xl font-bold text-white">
              {jobsData?.total ?? 0}
            </div>
          </div>
          <div className="h-9 w-px bg-slate-800" />
          <div>
            <div className="text-xs text-slate-400">Avg Match Score</div>
            <div className="text-2xl font-bold text-emerald-400">
              {jobsData?.average_score ?? 0}%
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="relative">
            <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
            <input
              type="text"
              value={filterText}
              onChange={(e) => setFilterText(e.target.value)}
              placeholder="Filter title, company, skill..."
              className="rounded-xl border border-slate-700 bg-slate-950 py-2 pl-9 pr-3 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-sm text-slate-200 transition hover:border-slate-500"
          >
            <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>

          <a
            href={api.getExportCsvUrl()}
            download="jobs.csv"
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-indigo-500"
          >
            <Download className="h-4 w-4" />
            Export CSV
          </a>
        </div>
      </div>

      {/* Job Cards */}
      {!filteredJobs.length ? (
        <div className="rounded-2xl border border-dashed border-slate-800 bg-slate-900/40 p-12 text-center">
          <Briefcase className="mx-auto h-8 w-8 text-slate-600" />
          <p className="mt-3 text-sm text-slate-400">
            No saved jobs match your filter yet. Run the agent to discover and save qualifying roles.
          </p>
        </div>
      ) : (
        <div className="grid gap-4">
          {filteredJobs.map((job, idx) => (
            <div
              key={`${job.url}-${idx}`}
              className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 transition hover:border-slate-700"
            >
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <h3 className="text-base font-semibold text-white">
                    {job.title || "Untitled Role"}
                  </h3>
                  <div className="mt-1 flex flex-wrap items-center gap-3 text-xs text-slate-400">
                    <span className="font-medium text-slate-200">
                      {job.company || "Unknown Company"}
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <MapPin className="h-3.5 w-3.5" />
                      {job.location || "Remote"}
                    </span>
                    {job.posted_date && <span>• {job.posted_date}</span>}
                  </div>
                </div>

                <div className="flex items-center gap-2.5">
                  <span
                    className={`rounded-full border px-3 py-1 text-xs font-semibold ${scoreBadgeClass(
                      job.match_score
                    )}`}
                  >
                    Match: {job.match_score}/100
                  </span>
                  {/^https?:\/\//i.test((job.url || "").trim()) && (
                    <a
                      href={job.url.trim()}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-200 hover:border-indigo-500 hover:text-indigo-300"
                    >
                      Apply
                      <ExternalLink className="h-3.5 w-3.5" />
                    </a>
                  )}
                  {job.url && (
                    <button
                      type="button"
                      onClick={() => handleDelete(job.url)}
                      disabled={deletingUrl === job.url}
                      title="Delete saved job"
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-300 transition hover:border-rose-500/60 hover:bg-rose-500/10 hover:text-rose-300 disabled:opacity-50"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                      Delete
                    </button>
                  )}
                </div>
              </div>

              {job.reason && (
                <p className="mt-3 text-sm text-slate-300">{job.reason}</p>
              )}

              <div className="mt-4 grid gap-3 sm:grid-cols-2">
                {job.matched_skills && (
                  <div>
                    <div className="mb-1.5 text-[11px] font-medium uppercase tracking-wide text-emerald-400">
                      Matched Skills
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {job.matched_skills
                        .split(",")
                        .map((s) => s.trim())
                        .filter(Boolean)
                        .slice(0, 12)
                        .map((skill, i) => (
                          <span
                            key={i}
                            className="rounded-md bg-emerald-500/10 px-2 py-0.5 text-xs text-emerald-300"
                          >
                            {skill}
                          </span>
                        ))}
                    </div>
                  </div>
                )}

                {job.missing_skills && (
                  <div>
                    <div className="mb-1.5 text-[11px] font-medium uppercase tracking-wide text-rose-400">
                      Missing / Gaps
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {job.missing_skills
                        .split(",")
                        .map((s) => s.trim())
                        .filter(Boolean)
                        .slice(0, 8)
                        .map((skill, i) => (
                          <span
                            key={i}
                            className="rounded-md bg-rose-500/10 px-2 py-0.5 text-xs text-rose-300"
                          >
                            {skill}
                          </span>
                        ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
