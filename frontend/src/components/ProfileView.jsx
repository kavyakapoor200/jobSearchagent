import { useEffect, useState } from "react";
import { CheckCircle2, FileUp, Loader2, RefreshCw, Save, Trash2, UserCheck } from "lucide-react";
import { api } from "../api";

export default function ProfileView({
  profileData,
  profileExists = false,
  onRefreshProfile,
  onProfileUpdated,
  onProfileDeleted,
}) {
  const [form, setForm] = useState({
    target_roles: "",
    locations: "",
    years_experience: 0,
    max_experience_years: 3,
    include_keywords: "",
    exclude_keywords: "",
    skills: [],
  });
  const [uploading, setUploading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");
  const [errorMsg, setErrorMsg] = useState("");

  useEffect(() => {
    if (profileData) {
      setForm({
        target_roles: (profileData.target_roles || []).join(", "),
        locations: (profileData.locations || []).join(", "),
        years_experience: profileData.years_experience ?? 0,
        max_experience_years: profileData.max_experience_years ?? 3,
        include_keywords: (profileData.include_keywords || []).join(", "),
        exclude_keywords: (profileData.exclude_keywords || []).join(", "),
        skills: profileData.skills || [],
      });
    }
  }, [profileData]);

  const handleFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setUploading(true);
    setStatusMsg("");
    setErrorMsg("");
    try {
      const res = await api.uploadResume(file);
      const rejectedCount = res.rejected_unverified_skills?.length || 0;
      const rejectedNote = rejectedCount
        ? ` (${rejectedCount} unverified skill${rejectedCount > 1 ? "s" : ""} filtered)`
        : "";
      setStatusMsg(
        `Extracted ${res.profile.skills.length} verified skills from ${file.name}${rejectedNote}.`
      );
      if (onProfileUpdated) onProfileUpdated(res.profile);
    } catch (err) {
      setErrorMsg(err.message || "Resume upload failed.");
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  const handleSavePreferences = async (e) => {
    e.preventDefault();
    setSaving(true);
    setStatusMsg("");
    setErrorMsg("");

    const splitCsv = (val) =>
      val
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);

    try {
      const parsedYears =
        form.years_experience === "" ? 0 : Number(form.years_experience);
      const parsedMaxExp =
        form.max_experience_years === "" ? 3 : Number(form.max_experience_years);
      const res = await api.updateProfile({
        target_roles: splitCsv(form.target_roles),
        locations: splitCsv(form.locations),
        years_experience: Number.isFinite(parsedYears) ? parsedYears : 0,
        max_experience_years: Number.isFinite(parsedMaxExp) ? parsedMaxExp : 3,
        include_keywords: splitCsv(form.include_keywords),
        exclude_keywords: splitCsv(form.exclude_keywords),
        skills: form.skills,
      });
      setStatusMsg("Candidate preferences saved to profile.json.");
      if (onProfileUpdated) onProfileUpdated(res.profile);
    } catch (err) {
      setErrorMsg(err.message || "Failed to save profile.");
    } finally {
      setSaving(false);
    }
  };

  const handleDeleteProfile = async () => {
    setDeleting(true);
    setStatusMsg("");
    setErrorMsg("");
    try {
      const res = await api.deleteProfile();
      setStatusMsg("Saved profile removed from disk.");
      if (onProfileDeleted) onProfileDeleted(res.profile);
    } catch (err) {
      setErrorMsg(err.message || "Failed to delete profile.");
    } finally {
      setDeleting(false);
    }
  };

  const handleRefresh = async () => {
    if (!onRefreshProfile) return;
    setRefreshing(true);
    setStatusMsg("");
    setErrorMsg("");
    try {
      await onRefreshProfile();
    } finally {
      setRefreshing(false);
    }
  };

  return (
    <div className="grid gap-6 lg:grid-cols-3">
      {/* Resume Upload Card */}
      <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
        <div className="flex items-center gap-2">
          <FileUp className="h-5 w-5 text-indigo-400" />
          <h2 className="text-base font-semibold text-white">
            Resume Parser
          </h2>
        </div>
        <p className="text-xs leading-relaxed text-slate-400">
          Upload a <code>.pdf</code>, <code>.txt</code>, <code>.md</code>, or{" "}
          <code>.tex</code> resume. Groq extracts structured preferences and
          verifies every skill directly against your resume text.
        </p>

        <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-950/60 p-6 text-center transition hover:border-indigo-500">
          {uploading ? (
            <Loader2 className="h-7 w-7 animate-spin text-indigo-400" />
          ) : (
            <FileUp className="h-7 w-7 text-slate-500" />
          )}
          <span className="mt-2 text-sm font-medium text-slate-200">
            {uploading ? "Extracting profile..." : "Click to upload resume"}
          </span>
          <span className="mt-1 text-xs text-slate-500">
            PDF, TXT, MD, or LaTeX
          </span>
          <input
            type="file"
            accept=".pdf,.txt,.md,.tex,.latex"
            onChange={handleFileUpload}
            disabled={uploading}
            className="hidden"
          />
        </label>

        {statusMsg && (
          <div className="flex items-center gap-2 rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-3 text-xs text-emerald-200">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
            <span>{statusMsg}</span>
          </div>
        )}
        {errorMsg && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
            {errorMsg}
          </div>
        )}
      </div>

      {/* Editable Preferences + Verified Skills */}
      <form
        onSubmit={handleSavePreferences}
        className="space-y-5 rounded-2xl border border-slate-800 bg-slate-900/70 p-6 lg:col-span-2"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2">
            <UserCheck className="h-5 w-5 text-emerald-400" />
            <h2 className="text-base font-semibold text-white">
              Candidate Profile (<code>profile.json</code>)
            </h2>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleRefresh}
              disabled={refreshing || saving || deleting}
              title="Refresh profile from disk"
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs font-medium text-slate-200 transition hover:border-slate-500 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? "animate-spin" : ""}`} />
              Refresh
            </button>
            {profileExists && (
              <button
                type="button"
                onClick={handleDeleteProfile}
                disabled={deleting || saving || uploading}
                title="Delete saved profile from disk"
                className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs font-medium text-rose-200 transition hover:bg-rose-500/20 disabled:opacity-50"
              >
                {deleting ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Trash2 className="h-3.5 w-3.5" />
                )}
                Delete
              </button>
            )}
            <button
              type="submit"
              disabled={saving || deleting}
              className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-50"
            >
              {saving ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Save className="h-3.5 w-3.5" />
              )}
              Save Changes
            </button>
          </div>
        </div>

        <div className="grid gap-4 sm:grid-cols-2">
          <InputField
            label="Target Roles (comma-separated)"
            value={form.target_roles}
            onChange={(v) => setForm({ ...form, target_roles: v })}
          />
          <InputField
            label="Preferred Locations"
            value={form.locations}
            onChange={(v) => setForm({ ...form, locations: v })}
          />
          <InputField
            label="Years of Experience"
            type="number"
            step="0.5"
            value={form.years_experience}
            onChange={(v) => setForm({ ...form, years_experience: v })}
          />
          <InputField
            label="Max Job Experience Cap (Years)"
            type="number"
            step="0.5"
            value={form.max_experience_years}
            onChange={(v) => setForm({ ...form, max_experience_years: v })}
          />
          <InputField
            label="Include Keywords"
            value={form.include_keywords}
            onChange={(v) => setForm({ ...form, include_keywords: v })}
          />
          <InputField
            label="Exclude Keywords"
            value={form.exclude_keywords}
            onChange={(v) => setForm({ ...form, exclude_keywords: v })}
          />
        </div>

        <div>
          <div className="mb-2 text-xs font-medium text-slate-300">
            Verified Authentic Skills ({form.skills.length})
          </div>
          <div className="flex flex-wrap gap-1.5 rounded-xl border border-slate-800 bg-slate-950/70 p-3">
            {!form.skills.length ? (
              <span className="text-xs text-slate-500">
                No skills loaded yet. Upload a resume to extract skills.
              </span>
            ) : (
              form.skills.map((skill, idx) => (
                <span
                  key={idx}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200"
                >
                  {skill}
                </span>
              ))
            )}
          </div>
        </div>
      </form>
    </div>
  );
}

function InputField({ label, value, onChange, type = "text", step }) {
  return (
    <label className="block">
      <span className="mb-1.5 block text-xs font-medium text-slate-400">
        {label}
      </span>
      <input
        type={type}
        step={step}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-indigo-500 focus:outline-none"
      />
    </label>
  );
}
