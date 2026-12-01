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
  } catch {
    // The error body was not JSON; fall back to the HTTP status.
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

export function startUpload(videoFile, telemetryFile) {
  const body = new FormData();
  body.append("video", videoFile, videoFile.name);
  if (telemetryFile) body.append("telemetry", telemetryFile, telemetryFile.name);
  return requestJson("/api/jobs", { method: "POST", body });
}

export function getJob(jobId) {
  return requestJson(`/api/jobs/${encodeURIComponent(jobId)}`);
}

export function artifactUrls(jobId) {
  const base = `/api/jobs/${encodeURIComponent(jobId)}`;
  return {
    zones: `${base}/zones`,
    plan: `${base}/plan`,
    detections: `${base}/detections`,
    trace: `${base}/trace`,
    facilities: `${base}/facilities`,
    georef: `${base}/georef`,
    download: {
      detectionsCsv: `${base}/download/detections.csv`,
      detectionsGeoJson: `${base}/download/detections.geojson`,
      zonesGeoJson: `${base}/download/zones.geojson`,
      planJson: `${base}/download/plan.json`,
      annotatedVideo: `${base}/download/annotated.mp4`,
    },
  };
}

export async function loadOptionalJson(url) {
  try {
    const response = await fetch(url, { headers: { Accept: "application/json" } });
    if (!response.ok) return null;
    return await response.json();
  } catch {
    return null;
  }
}

export async function loadJobData(jobId) {
  const urls = artifactUrls(jobId);
  const [zones, plan, detections, trace, facilities, georef] = await Promise.all([
    requestJson(urls.zones),
    requestJson(urls.plan),
    requestJson(urls.detections),
    requestJson(urls.trace),
    loadOptionalJson(urls.facilities),
    loadOptionalJson(urls.georef),
  ]);
  return { zones, plan, detections, trace, facilities, georef };
}

export async function probeVideo(url) {
  try {
    let response = await fetch(url, { method: "HEAD" });
    if (response.status === 405) {
      response = await fetch(url, { method: "GET", headers: { Range: "bytes=0-0" } });
    }
    if (!response.ok) return false;
    const contentType = response.headers.get("content-type") || "";
    return contentType.startsWith("video/");
  } catch {
    return false;
  }
}
