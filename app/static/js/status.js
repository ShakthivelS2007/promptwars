import { GEOREF_THRESHOLD_M } from "./config.js";
import { clampPercent, countOrNA, setWidthClass, textOrNA } from "./dom.js";

function statusSlug(status) {
  return String(status || "idle").toLowerCase().replace(/[^a-z0-9]+/g, "-");
}

function setProgress(refs, value) {
  const pct = clampPercent(value);
  setWidthClass(refs.progressFill, pct === null ? 0 : pct);
  if (pct === null) {
    refs.progressBar.removeAttribute("aria-valuenow");
    refs.progressLabel.textContent = "not available";
    return;
  }
  refs.progressBar.setAttribute("aria-valuenow", String(pct));
  refs.progressLabel.textContent = `${pct}%`;
}

export function updateStatus(refs, status) {
  if (!status) {
    refs.jobId.textContent = "not available";
    refs.state.textContent = "idle";
    refs.state.className = "status-value state-idle";
    refs.stage.textContent = "not available";
    refs.detections.textContent = "not available";
    refs.zones.textContent = "not available";
    refs.assignments.textContent = "not available";
    setProgress(refs, null);
    return;
  }
  refs.jobId.textContent = textOrNA(status.job_id);
  refs.state.textContent = textOrNA(status.status);
  refs.state.className = `status-value state-${statusSlug(status.status)}`;
  refs.stage.textContent = textOrNA(status.current_stage);
  refs.detections.textContent = countOrNA(status.detection_count);
  refs.zones.textContent = countOrNA(status.zone_count);
  refs.assignments.textContent = countOrNA(status.assignment_count);
  setProgress(refs, status.progress_pct);
}

function isSynthetic(data) {
  if (data.status && data.status.is_synthetic === true) return true;
  if (data.georef && data.georef.synthetic === true) return true;
  const collections = [data.zones, data.detections, data.facilities];
  for (const collection of collections) {
    const features = collection && Array.isArray(collection.features) ? collection.features : [];
    if (features.some((feature) => feature.properties?.is_synthetic === true)) return true;
  }
  return false;
}

function updateGeoref(node, report) {
  node.className = "badge badge-muted";
  node.title = `Badge passes when mean georeference error is at or below ${GEOREF_THRESHOLD_M} m.`;
  if (!report) {
    node.textContent = "Georef: not available";
    return;
  }
  const mean = report.mean_error_m;
  if (typeof mean !== "number" || !Number.isFinite(mean)) {
    node.textContent = "Georef: not available";
    return;
  }
  const pass = typeof report.pass === "boolean" ? report.pass : mean <= GEOREF_THRESHOLD_M;
  node.className = `badge ${pass ? "badge-ok" : "badge-danger"}`;
  node.textContent = `Georef ${pass ? "PASS" : "FAIL"} (mean ${mean.toFixed(1)} m)`;
}

export function updateBadges(refs, data) {
  refs.syntheticBadge.hidden = !isSynthetic(data);
  updateGeoref(refs.georefBadge, data.georef);
}

export function setErrorMessage(refs, message, hasRetry) {
  refs.errorMessage.textContent = message || "Something went wrong.";
  refs.retryButton.hidden = !hasRetry;
  refs.errorBox.hidden = false;
}

export function clearErrorMessage(refs) {
  refs.errorMessage.textContent = "";
  refs.retryButton.hidden = true;
  refs.errorBox.hidden = true;
}
