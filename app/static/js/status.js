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
  if (!data) return false;
  if (data.status && data.status.is_synthetic === true) return true;
  const collections = [data.zones, data.detections];
  for (const collection of collections) {
    const items = Array.isArray(collection) ? collection : [];
    if (items.some((item) => item && item.is_synthetic === true)) return true;
  }
  return false;
}

function updateGeoref(node) {
  node.className = "badge badge-muted";
  node.title = "The georeference accuracy report is not included in the job response.";
  node.textContent = "Georef: not available";
}

export function updateBadges(refs, data) {
  refs.syntheticBadge.hidden = !isSynthetic(data);
  updateGeoref(refs.georefBadge);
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
