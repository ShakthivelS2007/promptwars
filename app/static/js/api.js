export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function readError(response) {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail.map((item) => item.msg || "invalid request").join("; ");
    }
    if (body.detail && typeof body.detail === "object") return JSON.stringify(body.detail);
  } catch {
    // Non-JSON error body; fall back to the HTTP status.
  }
  return `Request failed with HTTP ${response.status}`;
}

export async function requestJson(url, options = {}) {
  const response = await fetch(url, {
    headers: { Accept: "application/json" },
    ...options,
  });
  if (!response.ok) throw new ApiError(await readError(response), response.status);
  return response.json();
}

export function startDemo() {
  return requestJson("/api/demo", { method: "POST" });
}

// POST /api/jobs accepts a JSON JobRequest (server-side source_uri) per the real backend;
// it does not expose multipart client file uploads.
export function startUpload(jobRequest) {
  return requestJson("/api/jobs", {
    method: "POST",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
    },
    body: JSON.stringify(jobRequest),
  });
}

export function getJob(jobId) {
  return requestJson(`/api/jobs/${encodeURIComponent(jobId)}`);
}

export function jobUrl(jobId) {
  return `/api/jobs/${encodeURIComponent(jobId)}`;
}
