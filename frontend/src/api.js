const API_BASE = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    credentials: "include",
    ...options,
  });
  const contentType = res.headers.get("content-type") || "";
  const data = contentType.includes("application/json")
    ? await res.json()
    : await res.text();

  if (!res.ok) {
    const message =
      (typeof data === "object" && data?.detail) ||
      (typeof data === "string" && data) ||
      `Request failed (${res.status})`;
    throw new Error(message);
  }
  return data;
}

export const api = {
  getHealth: () => request("/api/health"),
  getAuthMe: () => request("/api/auth/me"),
  register: (payload) =>
    request("/api/auth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  login: (payload) =>
    request("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  startGuest: () =>
    request("/api/auth/guest", {
      method: "POST",
    }),
  logout: () =>
    request("/api/auth/logout", {
      method: "POST",
    }),
  getProfile: () => request("/api/profile"),
  updateProfile: (profile) =>
    request("/api/profile", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(profile),
    }),
  deleteProfile: () =>
    request("/api/profile", {
      method: "DELETE",
    }),
  uploadResume: (file) => {
    const formData = new FormData();
    formData.append("file", file);
    return request("/api/profile/upload", {
      method: "POST",
      body: formData,
    });
  },
  getJobs: () => request("/api/jobs"),
  saveJob: (payload) =>
    request("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  deleteJob: (url) =>
    request(`/api/jobs?url=${encodeURIComponent(url)}`, {
      method: "DELETE",
    }),
  getExportCsvUrl: () => `${API_BASE}/api/jobs/export`,
  runAgent: (payload) =>
    request("/api/agent/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  resumeAgent: (payload) =>
    request("/api/agent/resume", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};
