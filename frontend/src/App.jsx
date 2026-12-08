import { useCallback, useEffect, useState } from "react";
import { Bot, Briefcase, Cpu, Loader2, LogOut, User } from "lucide-react";
import { api } from "./api";
import AgentWorkspace from "./components/AgentWorkspace";
import AuthView from "./components/AuthView";
import SavedJobsView from "./components/SavedJobsView";
import ProfileView from "./components/ProfileView";

export default function App() {
  const [activeTab, setActiveTab] = useState("agent");
  const [auth, setAuth] = useState(null);
  const [authLoading, setAuthLoading] = useState(true);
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

  const refreshAuth = useCallback(async () => {
    try {
      const me = await api.getAuthMe();
      setAuth(me);
      return me;
    } catch {
      setAuth({ authenticated: false, require_auth: true });
      return null;
    } finally {
      setAuthLoading(false);
    }
  }, []);

  useEffect(() => {
    api.getHealth().then(setHealth).catch(() => {});
    refreshAuth().then((me) => {
      if (me?.authenticated || me?.require_auth === false) {
        refreshProfile();
        refreshJobs();
      }
    });
  }, [refreshAuth, refreshProfile, refreshJobs]);

  const handleAuthenticated = async (authPayload) => {
    setAuth(authPayload);
    setActiveTab("agent");
    await Promise.all([refreshProfile(), refreshJobs()]);
  };

  const handleLogout = async () => {
    try {
      await api.logout();
    } catch {
      // clear UI session regardless
    }
    setAuth({ authenticated: false, require_auth: true, mode: null, user: null, guest: null });
    setProfile(null);
    setProfileExists(false);
    setJobsData({ total: 0, average_score: 0, jobs: [] });
    setActiveTab("agent");
  };

  if (authLoading) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-950 text-slate-400">
        <Loader2 className="h-6 w-6 animate-spin text-indigo-400" />
      </div>
    );
  }

  if (auth?.require_auth !== false && !auth?.authenticated) {
    return <AuthView onAuthenticated={handleAuthenticated} />;
  }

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

          {/* Live Telemetry & Session Pills */}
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

            {auth?.authenticated && (
              <>
                {auth.mode === "guest" ? (
                  <span className="rounded-full border border-amber-500/40 bg-amber-500/10 px-2.5 py-1 text-amber-200">
                    Guest Demo •{" "}
                    {auth.guest?.has_active_hitl
                      ? "HITL Paused"
                      : (auth.guest?.runs_used ?? 0) >= (auth.guest?.runs_limit ?? 1)
                      ? "Demo Used"
                      : "1 Run Left"}
                  </span>
                ) : (
                  <span className="rounded-full border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-1 text-indigo-200">
                    {auth.user?.name || auth.user?.email}
                  </span>
                )}
                <button
                  type="button"
                  onClick={handleLogout}
                  className="inline-flex items-center gap-1 rounded-full border border-slate-700 bg-slate-900 px-2.5 py-1 text-slate-300 transition hover:border-slate-500 hover:text-white"
                >
                  <LogOut className="h-3 w-3" />
                  {auth.mode === "guest" ? "Sign In" : "Logout"}
                </button>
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

      {/* Main Content — keep tab views mounted so in-memory run results persist across tab switches, clearing only on browser refresh/close */}
      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6">
        <div className={activeTab === "agent" ? "" : "hidden"}>
          <AgentWorkspace
            onJobsUpdated={refreshJobs}
            savedJobs={jobsData?.jobs || []}
            profileExists={profileExists}
            onGoToProfile={() => setActiveTab("profile")}
            authState={auth}
            onGuestUpdated={(guestState) =>
              setAuth((prev) => (prev ? { ...prev, guest: guestState } : prev))
            }
            onSwitchToAuth={handleLogout}
          />
        </div>
        <div className={activeTab === "jobs" ? "" : "hidden"}>
          <SavedJobsView
            jobsData={jobsData}
            loading={loadingJobs}
            onRefresh={refreshJobs}
          />
        </div>
        <div className={activeTab === "profile" ? "" : "hidden"}>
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
        </div>
      </main>
    </div>
  );
}
