import { useCallback, useEffect, useState } from "react";
import { Bot, Briefcase, Cpu, User } from "lucide-react";
import { api } from "./api";
import AgentWorkspace from "./components/AgentWorkspace";
import SavedJobsView from "./components/SavedJobsView";
import ProfileView from "./components/ProfileView";

export default function App() {
  const [activeTab, setActiveTab] = useState("agent");
  const [health, setHealth] = useState(null);
  const [profile, setProfile] = useState(null);
  const [profileExists, setProfileExists] = useState(false);
  const [jobsData, setJobsData] = useState({ total: 0, average_score: 0, jobs: [] });
  const [loadingJobs, setLoadingJobs] = useState(false);

  const refreshProfile = useCallback(async () => {
    try {
      const res = await api.getProfile();
      setProfile(res.profile);
      setProfileExists(Boolean(res.exists));
    } catch {
      // keep existing state on transient errors
    }
  }, []);

  const refreshJobs = useCallback(async () => {
    setLoadingJobs(true);
    try {
      const data = await api.getJobs();
      setJobsData(data);
    } catch {
      // keep existing state on transient errors
    } finally {
      setLoadingJobs(false);
    }
  }, []);

  useEffect(() => {
    api.getHealth().then(setHealth).catch(() => {});
    refreshProfile();
    refreshJobs();
  }, [refreshProfile, refreshJobs]);

  const tabs = [
    { id: "agent", label: "Agent Workspace", icon: Bot },
    {
      id: "jobs",
      label: `Saved Jobs (${jobsData?.total ?? 0})`,
      icon: Briefcase,
    },
    { id: "profile", label: "Candidate Profile", icon: User },
  ];

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Navbar */}
      <header className="sticky top-0 z-20 border-b border-slate-800 bg-slate-950/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 shadow-lg shadow-indigo-600/30">
              <Cpu className="h-5 w-5 text-white" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-white">
                JobSearchAgent
              </h1>
              <p className="text-[11px] text-slate-400">
                LangGraph HITL • Firecrawl HTTP MCP • Langfuse OTel
              </p>
            </div>
          </div>

          {/* Live Telemetry Pills */}
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {health && (
              <>
                <span className="rounded-full border border-slate-800 bg-slate-900 px-2.5 py-1 font-mono text-slate-300">
                  {health.model}
                </span>
                <span
                  className={`rounded-full border px-2.5 py-1 ${
                    health.langfuse_enabled
                      ? "border-cyan-500/30 bg-cyan-500/10 text-cyan-300"
                      : "border-slate-700 bg-slate-900 text-slate-400"
                  }`}
                >
                  Langfuse: {health.langfuse_enabled ? "Active" : "Off"}
                </span>
                <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-emerald-300">
                  MCP: {health.firecrawl_transport}
                </span>
              </>
            )}
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="mx-auto flex max-w-6xl gap-1 px-4 sm:px-6">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex items-center gap-2 border-b-2 px-4 py-2.5 text-sm font-medium transition ${
                  active
                    ? "border-indigo-500 text-indigo-300"
                    : "border-transparent text-slate-400 hover:text-slate-200"
                }`}
              >
                <Icon className="h-4 w-4" />
                {tab.label}
              </button>
            );
          })}
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6">
        {activeTab === "agent" && (
          <AgentWorkspace
            onJobsUpdated={refreshJobs}
            profileExists={profileExists}
            onGoToProfile={() => setActiveTab("profile")}
          />
        )}
        {activeTab === "jobs" && (
          <SavedJobsView
            jobsData={jobsData}
            loading={loadingJobs}
            onRefresh={refreshJobs}
          />
        )}
        {activeTab === "profile" && (
          <ProfileView
            profileData={profile}
            profileExists={profileExists}
            onRefreshProfile={refreshProfile}
            onProfileUpdated={(updated) => {
              setProfile(updated);
              setProfileExists(true);
            }}
            onProfileDeleted={(resetProfile) => {
              setProfile(resetProfile);
              setProfileExists(false);
            }}
          />
        )}
      </main>
    </div>
  );
}
