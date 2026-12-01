import {
  getJob,
  startDemo,
} from "./js/api.js";
import { POLL_INTERVAL_MS } from "./js/config.js";
import { numberOrNA, textOrNA } from "./js/dom.js";
import { loadFixtures } from "./js/fixtures.js";
import { MapView } from "./js/map.js";
import {
  initTabs,
  renderDownloads,
  renderPlan,
  renderPriorities,
  renderTrace,
} from "./js/panel.js";
import {
  clearErrorMessage,
  setErrorMessage,
  updateBadges,
  updateStatus,
} from "./js/status.js";

const byId = (id) => document.getElementById(id);

const statusRefs = {
  jobId: byId("job-id"),
  state: byId("job-state"),
  stage: byId("job-stage"),
  detections: byId("detection-count"),
  zones: byId("zone-count"),
  assignments: byId("assignment-count"),
  progressBar: byId("job-progress"),
  progressFill: byId("progress-fill"),
  progressLabel: byId("progress-label"),
  syntheticBadge: byId("synthetic-badge"),
  georefBadge: byId("georef-badge"),
  errorBox: byId("error-box"),
  errorMessage: byId("error-message"),
  retryButton: byId("retry-button"),
};

const ui = {
  runDemo: byId("run-demo"),
  uploadForm: byId("upload-form"),
  videoInput: byId("video-input"),
  telemetryInput: byId("telemetry-input"),
  uploadSubmit: byId("upload-submit"),
  fixtureNote: byId("fixture-note"),
  fixtureBadge: byId("fixture-badge"),
  statusCard: byId("status-card"),
  mapSummary: byId("map-summary"),
  mapEmpty: byId("map-empty"),
  selectionBar: byId("selection-bar"),
  selectionLabel: byId("selection-label"),
  clearSelection: byId("clear-selection"),
  prioritySummary: byId("priority-summary"),
  planSummary: byId("plan-summary"),
  traceSummary: byId("trace-summary"),
  downloadsSummary: byId("downloads-summary"),
  prioritiesContent: byId("priorities-content"),
  planContent: byId("plan-content"),
  traceContent: byId("trace-content"),
  downloadsContent: byId("downloads-content"),
};

const state = {
  fixture: false,
  jobId: null,
  detail: null,
  selectedZoneId: null,
  pollTimer: null,
  retryAction: null,
  videoUrl: null,
  videoAvailable: false,
  fixtureCsvUrl: null,
};

let mapView = null;
let tabs = null;

function countLabel(count, singular, plural) {
  return `${count} ${count === 1 ? singular : plural}`;
}

function fixtureRequested() {
  const value = new URLSearchParams(window.location.search).get("fixture");
  return value === "1" || value === "true";
}

function showError(message, retry) {
  state.retryAction = typeof retry === "function" ? retry : null;
  setErrorMessage(statusRefs, message, Boolean(state.retryAction));
}

function hideError() {
  state.retryAction = null;
  clearErrorMessage(statusRefs);
}

function setBusy(busy) {
  const disabled = Boolean(busy) || state.fixture;
  ui.runDemo.disabled = disabled;
  ui.uploadSubmit.disabled = disabled;
  ui.videoInput.disabled = disabled;
  ui.telemetryInput.disabled = disabled;
  ui.statusCard.setAttribute("aria-busy", String(Boolean(busy)));
}

function setFixtureModeUi(enabled) {
  state.fixture = enabled;
  ui.fixtureBadge.hidden = !enabled;
  ui.fixtureNote.hidden = !enabled;
  setBusy(false);
}

function findZone(zoneId) {
  if (!zoneId) return null;
  const zones = state.detail && Array.isArray(state.detail.zones) ? state.detail.zones : [];
  return zones.find((z) => z.zone_id === zoneId) || null;
}

function updateSelectionUi() {
  const zone = findZone(state.selectedZoneId);
  if (!zone) {
    ui.selectionBar.hidden = true;
    ui.selectionLabel.textContent = "not available";
    return;
  }
  const parts = [
    textOrNA(zone.zone_id),
    `Tier: ${textOrNA(zone.priority_tier)}`,
    `Score ${numberOrNA(zone.priority_score, 2)}`,
  ];
  ui.selectionLabel.textContent = parts.join(" · ");
  ui.selectionBar.hidden = false;
}

function updateMapSummary(stats) {
  if (!stats) {
    ui.mapSummary.textContent = "Map is not available.";
    ui.mapEmpty.hidden = true;
    return;
  }
  const detail = state.detail;
  const loaded = detail !== null && detail.zones !== null;
  if (!loaded) {
    ui.mapSummary.textContent = "Map ready. Run a demo or load fixture mode.";
    ui.mapEmpty.hidden = true;
    return;
  }
  const mappedText =
    stats.mapped === stats.detections
      ? `${countLabel(stats.mapped, "detection", "detections")} mapped`
      : `${stats.mapped} of ${stats.detections} detections mapped`;
  const parts = [
    countLabel(stats.zones, "zone", "zones"),
    countLabel(stats.routes, "route", "routes"),
    mappedText,
  ];
  ui.mapSummary.textContent = parts.join(" · ");
  ui.mapEmpty.hidden = !(stats.zones === 0);
}

function updateSummaries(stats) {
  const detail = state.detail;
  const zones = detail && Array.isArray(detail.zones) ? detail.zones : [];
  const assignments = detail && Array.isArray(detail.assignments) ? detail.assignments : [];
  const traces = detail && Array.isArray(detail.traces) ? detail.traces : [];
  const loaded = detail !== null && detail.zones !== null;
  if (loaded && zones.length === 0) {
    ui.prioritySummary.textContent = "No incident zones were detected for this job.";
  } else if (zones.length > 0) {
    ui.prioritySummary.textContent = `${countLabel(zones.length, "zone", "zones")} ranked by priority score.`;
  } else {
    ui.prioritySummary.textContent = "No zones loaded yet.";
  }
  ui.planSummary.textContent = detail && detail.assignments !== undefined
    ? `${countLabel(assignments.length, "assignment", "assignments")} produced.`
    : "No plan loaded yet.";
  ui.traceSummary.textContent = Array.isArray(detail && detail.traces)
    ? `${countLabel(traces.length, "agent step", "agent steps")}, ordered by step index.`
    : "No trace loaded yet.";
  if (state.fixture) {
    ui.downloadsSummary.textContent = "Fixture files are listed below; no annotated video is bundled.";
  } else if (state.jobId) {
    ui.downloadsSummary.textContent = `Artifacts for job ${state.jobId}.`;
  } else {
    ui.downloadsSummary.textContent = "No job artifacts loaded yet.";
  }
  updateMapSummary(stats);
}

function renderPriorityAndPlan() {
  const detail = state.detail;
  const zones = detail && Array.isArray(detail.zones) ? detail.zones : [];
  const emptyText =
    detail !== null && detail.zones !== null
      ? "No incident zones were detected for this job."
      : "No incident zones loaded yet. Run a demo or enable fixture mode.";
  renderPriorities(
    ui.prioritiesContent,
    zones,
    state.selectedZoneId,
    (zoneId) => selectZone(zoneId, false),
    emptyText,
  );
  renderPlan(
    ui.planContent,
    detail && Array.isArray(detail.assignments) ? detail.assignments : [],
    state.selectedZoneId,
    (zoneId) => selectZone(zoneId, true),
  );
}

function renderPanels() {
  const detail = state.detail;
  renderPriorityAndPlan();
  renderTrace(ui.traceContent, detail && Array.isArray(detail.traces) ? detail.traces : []);
  renderDownloads(ui.downloadsContent, {
    artifacts: detail && detail.artifacts,
    notes: detail && Array.isArray(detail.notes) ? detail.notes : [],
  });
}

function renderAll() {
  const detail = state.detail;
  updateStatus(statusRefs, detail);
  updateBadges(statusRefs, detail);
  const stats = mapView ? mapView.render(detail || {}) : null;
  renderPanels();
  updateSelectionUi();
  updateSummaries(stats);
}

function selectZone(zoneId, focusDetails) {
  const next = zoneId && zoneId !== state.selectedZoneId ? zoneId : null;
  state.selectedZoneId = next;
  if (mapView) mapView.setSelectedZone(next);
  renderPriorityAndPlan();
  updateSelectionUi();
  if (next && focusDetails && tabs) tabs.activatePanel("panel-priorities");
}

function clearPollTimer() {
  if (state.pollTimer !== null) {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }
}

function resetBlobUrls() {
  if (state.fixtureCsvUrl) {
    URL.revokeObjectURL(state.fixtureCsvUrl);
    state.fixtureCsvUrl = null;
  }
}

function beginJob(jobId, jobStatus) {
  state.jobId = jobId;
  state.detail = {
    job_id: jobStatus.job_id,
    status: jobStatus.status,
    progress_pct: jobStatus.progress_pct,
    current_stage: jobStatus.current_stage,
    created_at_utc: jobStatus.created_at_utc,
    updated_at_utc: jobStatus.updated_at_utc,
    error_message: jobStatus.error_message,
    detection_count: jobStatus.detection_count,
    zone_count: jobStatus.zone_count,
    assignment_count: jobStatus.assignment_count,
    is_synthetic: jobStatus.is_synthetic,
    zones: [],
    detections: [],
    assignments: [],
    traces: [],
    notes: [],
    artifacts: {},
    blocked_roads: 0,
  };
  state.selectedZoneId = null;
  state.videoUrl = null;
  state.videoAvailable = false;
  resetBlobUrls();
  if (mapView) mapView.setSelectedZone(null);
  hideError();
  renderAll();
  pollStatus(jobId);
}

async function loadResultsFromDetail(jobId) {
  try {
    const detail = await getJob(jobId);
    if (state.jobId !== jobId) return;
    state.detail = detail;
    setBusy(false);
    renderAll();
    hideError();
  } catch (error) {
    if (state.jobId !== jobId) return;
    setBusy(false);
    showError(`Results could not be loaded: ${error.message}`, () => {
      setBusy(true);
      loadResultsFromDetail(jobId);
    });
  }
}

async function pollStatus(jobId) {
  clearPollTimer();
  try {
    const detail = await getJob(jobId);
    if (state.jobId !== jobId) return;
    state.detail = detail;
    updateStatus(statusRefs, detail);
    updateBadges(statusRefs, detail);
    const stats = mapView ? mapView.render(detail) : null;
    renderPanels();
    updateSelectionUi();
    updateSummaries(stats);
    if (detail.status === "completed") {
      clearPollTimer();
      setBusy(false);
      hideError();
      return;
    }
    if (detail.status === "failed") {
      clearPollTimer();
      setBusy(false);
      const message = detail.error_message || "The job failed without an error message.";
      showError(message, () => pollStatus(jobId));
      return;
    }
    state.pollTimer = setTimeout(() => pollStatus(jobId), POLL_INTERVAL_MS);
  } catch (error) {
    if (state.jobId !== jobId) return;
    setBusy(false);
    showError(`Could not fetch job status: ${error.message}`, () => {
      setBusy(true);
      pollStatus(jobId);
    });
  }
}

async function startDemoFlow() {
  if (state.fixture) return;
  hideError();
  setBusy(true);
  try {
    const jobStatus = await startDemo();
    const jobId = jobStatus && jobStatus.job_id;
    if (!jobId) throw new Error("The demo endpoint did not return a job_id.");
    beginJob(jobId, jobStatus);
  } catch (error) {
    setBusy(false);
    showError(`Could not start the demo: ${error.message}`, startDemoFlow);
  }
}

function handleUpload(event) {
  event.preventDefault();
  if (state.fixture) return;
  showError(
    "File upload isn't exposed by this backend version: POST /api/jobs accepts a JSON JobRequest " +
      "with a server-side source_uri, not multipart client files. Use 'Run demo' to process the bundled clip.",
    null,
  );
}

async function loadFixtureMode() {
  setFixtureModeUi(true);
  setBusy(true);
  hideError();
  try {
    const loaded = await loadFixtures();
    const status = loaded.status || {};
    const detail = {
      job_id: status.job_id,
      status: status.status,
      progress_pct: status.progress_pct,
      current_stage: status.current_stage,
      created_at_utc: status.created_at_utc,
      updated_at_utc: status.updated_at_utc,
      error_message: status.error_message,
      detection_count: status.detection_count,
      zone_count: status.zone_count,
      assignment_count: status.assignment_count,
      is_synthetic: status.is_synthetic,
      zones: Array.isArray(loaded.zones) ? loaded.zones : [],
      detections: Array.isArray(loaded.detections) ? loaded.detections : [],
      assignments: Array.isArray(loaded.plan) ? loaded.plan : [],
      traces: Array.isArray(loaded.trace) ? loaded.trace : [],
      notes: Array.isArray(status.notes) ? status.notes : [],
      artifacts: status.artifacts && typeof status.artifacts === "object" ? status.artifacts : {},
      blocked_roads: typeof status.blocked_roads === "number" ? status.blocked_roads : 0,
    };
    state.jobId = detail.job_id;
    state.detail = detail;
    state.selectedZoneId = null;
    state.videoUrl = null;
    state.videoAvailable = false;
    resetBlobUrls();
    renderAll();
  } catch (error) {
    showError(`Fixture mode could not load: ${error.message}`, loadFixtureMode);
  } finally {
    setBusy(false);
  }
}

function retryLastAction() {
  const action = state.retryAction;
  hideError();
  if (typeof action === "function") action();
}

function wireEvents() {
  ui.runDemo.addEventListener("click", startDemoFlow);
  ui.uploadForm.addEventListener("submit", handleUpload);
  ui.clearSelection.addEventListener("click", () => selectZone(null, false));
  statusRefs.retryButton.addEventListener("click", retryLastAction);
}

function init() {
  tabs = initTabs(document.querySelector(".tabs"));
  wireEvents();
  try {
    mapView = new MapView("map", (zoneId) => selectZone(zoneId, true));
  } catch (error) {
    showError(error.message, null);
  }
  updateStatus(statusRefs, null);
  updateBadges(statusRefs, null);
  renderPanels();
  updateSelectionUi();
  updateSummaries(mapView ? mapView.getStats() : null);
  if (fixtureRequested()) loadFixtureMode();
}

init();
