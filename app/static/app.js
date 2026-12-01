import {
  artifactUrls,
  getJob,
  loadJobData,
  probeVideo,
  startDemo,
  startUpload,
} from "./js/api.js";
import { POLL_INTERVAL_MS } from "./js/config.js";
import { numberOrNA, textOrNA } from "./js/dom.js";
import { fixtureUrl, loadFixtures } from "./js/fixtures.js";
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
  status: null,
  data: emptyData(),
  selectedZoneId: null,
  pollTimer: null,
  retryAction: null,
  videoUrl: null,
  videoAvailable: false,
  fixtureCsvUrl: null,
};

let mapView = null;
let tabs = null;

function emptyData() {
  return {
    zones: null,
    plan: null,
    detections: null,
    trace: null,
    facilities: null,
    georef: null,
  };
}

function featuresOf(collection) {
  return collection && Array.isArray(collection.features) ? collection.features : [];
}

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
  return featuresOf(state.data.zones).find((f) => f.properties?.zone_id === zoneId) || null;
}

function updateSelectionUi() {
  const zone = findZone(state.selectedZoneId);
  if (!zone) {
    ui.selectionBar.hidden = true;
    ui.selectionLabel.textContent = "not available";
    return;
  }
  const props = zone.properties || {};
  const parts = [
    textOrNA(props.zone_id),
    `Tier: ${textOrNA(props.priority_tier)}`,
    `Score ${numberOrNA(props.priority_score, 2)}`,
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
  const loaded = state.data.zones !== null;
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
  if (stats.facilities > 0) parts.push(countLabel(stats.facilities, "facility", "facilities"));
  ui.mapSummary.textContent = parts.join(" · ");
  ui.mapEmpty.hidden = !(stats.zones === 0);
}

function updateSummaries(stats) {
  const zones = featuresOf(state.data.zones);
  const plan = state.data.plan || {};
  const assignments = Array.isArray(plan.assignments) ? plan.assignments : [];
  const unmet = Array.isArray(plan.unmet) ? plan.unmet : [];
  const trace = Array.isArray(state.data.trace) ? state.data.trace : [];
  if (state.data.zones !== null && zones.length === 0) {
    ui.prioritySummary.textContent = "No incident zones were detected for this job.";
  } else if (zones.length > 0) {
    ui.prioritySummary.textContent = `${countLabel(zones.length, "zone", "zones")} ranked by priority score.`;
  } else {
    ui.prioritySummary.textContent = "No zones loaded yet.";
  }
  ui.planSummary.textContent = state.data.plan
    ? `${countLabel(assignments.length, "assignment", "assignments")} · ${countLabel(unmet.length, "unmet need", "unmet needs")}.`
    : "No plan loaded yet.";
  ui.traceSummary.textContent = Array.isArray(state.data.trace)
    ? `${countLabel(trace.length, "agent step", "agent steps")}, ordered by step index.`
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
  const zones = featuresOf(state.data.zones);
  const emptyText =
    state.data.zones !== null
      ? "No incident zones were detected for this job."
      : "No incident zones loaded yet. Run a demo or enable fixture mode.";
  renderPriorities(
    ui.prioritiesContent,
    zones,
    state.selectedZoneId,
    (zoneId) => selectZone(zoneId, false),
    emptyText,
  );
  renderPlan(ui.planContent, state.data.plan, state.selectedZoneId, (zoneId) =>
    selectZone(zoneId, true),
  );
}

function renderPanels() {
  renderPriorityAndPlan();
  renderTrace(ui.traceContent, state.data.trace);
  renderDownloads(ui.downloadsContent, buildDownloadOptions());
}

function renderAll() {
  const data = { ...state.data, status: state.status };
  updateStatus(statusRefs, state.status);
  updateBadges(statusRefs, data);
  const stats = mapView ? mapView.render(state.data) : null;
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

function assignData(data) {
  state.data = {
    zones: data.zones || null,
    plan: data.plan || null,
    detections: data.detections || null,
    trace: data.trace || null,
    facilities: data.facilities || null,
    georef: data.georef || null,
  };
}

function beginJob(jobId) {
  state.jobId = jobId;
  state.status = {
    job_id: jobId,
    status: "pending",
    progress_pct: 0,
    current_stage: "Job submitted",
    is_synthetic: false,
  };
  state.data = emptyData();
  state.selectedZoneId = null;
  state.videoUrl = null;
  state.videoAvailable = false;
  resetBlobUrls();
  if (mapView) mapView.setSelectedZone(null);
  hideError();
  renderAll();
  pollStatus(jobId);
}

async function loadResults(jobId) {
  try {
    const urls = artifactUrls(jobId);
    const [data, videoAvailable] = await Promise.all([
      loadJobData(jobId),
      probeVideo(urls.download.annotatedVideo),
    ]);
    if (state.jobId !== jobId) return;
    assignData(data);
    state.videoAvailable = Boolean(videoAvailable);
    state.videoUrl = videoAvailable ? urls.download.annotatedVideo : null;
    state.selectedZoneId = null;
    setBusy(false);
    renderAll();
    hideError();
  } catch (error) {
    if (state.jobId !== jobId) return;
    setBusy(false);
    showError(`Results could not be loaded: ${error.message}`, () => {
      setBusy(true);
      loadResults(jobId);
    });
  }
}

async function pollStatus(jobId) {
  clearPollTimer();
  try {
    const status = await getJob(jobId);
    if (state.jobId !== jobId) return;
    state.status = status;
    updateStatus(statusRefs, status);
    updateBadges(statusRefs, { ...state.data, status });
    if (status.status === "completed") {
      await loadResults(jobId);
      return;
    }
    if (status.status === "failed") {
      setBusy(false);
      const message = status.error_message || "The job failed without an error message.";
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
    const response = await startDemo();
    const jobId = response && response.job_id;
    if (!jobId) throw new Error("The demo endpoint did not return a job_id.");
    beginJob(jobId);
  } catch (error) {
    setBusy(false);
    showError(`Could not start the demo: ${error.message}`, startDemoFlow);
  }
}

async function submitUpload(video, telemetry) {
  if (state.fixture) return;
  hideError();
  setBusy(true);
  try {
    const response = await startUpload(video, telemetry);
    const jobId = response && response.job_id;
    if (!jobId) throw new Error("The upload endpoint did not return a job_id.");
    beginJob(jobId);
  } catch (error) {
    setBusy(false);
    showError(`Upload failed: ${error.message}`, () => submitUpload(video, telemetry));
  }
}

function handleUpload(event) {
  event.preventDefault();
  if (state.fixture) return;
  const video = ui.videoInput.files?.[0];
  if (!video) {
    showError("Choose a video file before uploading.", null);
    ui.videoInput.focus();
    return;
  }
  const telemetry = ui.telemetryInput.files?.[0] || null;
  submitUpload(video, telemetry);
}

function csvEscape(value) {
  const text = value === null || value === undefined ? "" : String(value);
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

function buildDetectionsCsv(collection) {
  const features = featuresOf(collection);
  if (features.length === 0) return null;
  const header = [
    "object_class",
    "track_id",
    "confidence",
    "damage_level",
    "frame_index",
    "timestamp_utc",
    "lat",
    "lon",
  ];
  const rows = features.map((feature) => {
    const props = feature.properties || {};
    const coords = feature.geometry?.coordinates || [];
    return [
      props.object_class,
      props.track_id,
      props.confidence,
      props.damage_level,
      props.frame_index,
      props.timestamp_utc,
      coords[1],
      coords[0],
    ]
      .map(csvEscape)
      .join(",");
  });
  return [header.join(","), ...rows].join("\n");
}

function createDetectionsCsvUrl() {
  if (state.fixtureCsvUrl) return state.fixtureCsvUrl;
  const csv = buildDetectionsCsv(state.data.detections);
  if (!csv) return null;
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  state.fixtureCsvUrl = URL.createObjectURL(blob);
  return state.fixtureCsvUrl;
}

function fixtureDownloadOptions() {
  return {
    links: [
      { label: "Detections CSV", href: createDetectionsCsvUrl(), download: "detections.csv" },
      {
        label: "Detections GeoJSON",
        href: fixtureUrl("detections"),
        download: "detections.geojson",
      },
      { label: "Zones GeoJSON", href: fixtureUrl("zones"), download: "zones.geojson" },
      { label: "Plan JSON", href: fixtureUrl("plan"), download: "plan.json" },
      { label: "Annotated video", href: null },
    ],
    videoUrl: null,
    videoAvailable: false,
    note: "Fixture downloads use the static demo files; no annotated video is bundled.",
  };
}

function jobDownloadOptions() {
  if (!state.jobId) {
    return {
      links: [
        { label: "Detections CSV", href: null },
        { label: "Detections GeoJSON", href: null },
        { label: "Zones GeoJSON", href: null },
        { label: "Plan JSON", href: null },
        { label: "Annotated video", href: null },
      ],
      videoUrl: null,
      videoAvailable: false,
      note: "Run a demo or upload imagery to enable downloads.",
    };
  }
  const urls = artifactUrls(state.jobId);
  return {
    links: [
      {
        label: "Detections CSV",
        href: urls.download.detectionsCsv,
        download: "detections.csv",
      },
      {
        label: "Detections GeoJSON",
        href: urls.download.detectionsGeoJson,
        download: "detections.geojson",
      },
      { label: "Zones GeoJSON", href: urls.download.zonesGeoJson, download: "zones.geojson" },
      { label: "Plan JSON", href: urls.download.planJson, download: "plan.json" },
      {
        label: "Annotated video",
        href: state.videoAvailable ? urls.download.annotatedVideo : null,
        download: "annotated.mp4",
      },
    ],
    videoUrl: state.videoUrl,
    videoAvailable: state.videoAvailable,
    note: state.videoAvailable ? null : "Annotated video is not available for this job.",
  };
}

function buildDownloadOptions() {
  return state.fixture ? fixtureDownloadOptions() : jobDownloadOptions();
}

function applyFixtureData(data) {
  state.jobId = data.status?.job_id || null;
  state.status = data.status || null;
  assignData(data);
  state.selectedZoneId = null;
  state.videoUrl = null;
  state.videoAvailable = false;
  resetBlobUrls();
}

async function loadFixtureMode() {
  setFixtureModeUi(true);
  setBusy(true);
  hideError();
  try {
    const data = await loadFixtures();
    applyFixtureData(data);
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
  updateBadges(statusRefs, { ...state.data, status: null });
  renderPanels();
  updateSelectionUi();
  updateSummaries(mapView ? mapView.getStats() : null);
  if (fixtureRequested()) loadFixtureMode();
}

init();
