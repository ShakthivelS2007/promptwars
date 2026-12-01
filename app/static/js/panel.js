import { PRIORITY_COMPONENTS } from "./config.js";
import {
  clear,
  countOrNA,
  el,
  link,
  metaLine,
  numberOrNA,
  textOrNA,
  widthClass,
} from "./dom.js";

const TIERS = new Set(["critical", "high", "moderate", "low"]);

function emptyMessage(text) {
  return el("p", "empty", text);
}

function tierSlug(value) {
  const key = String(value || "").toLowerCase();
  return TIERS.has(key) ? key : "unknown";
}

function tierBadge(tier) {
  return el("span", `badge tier-${tierSlug(tier)}`, `Tier: ${textOrNA(tier)}`);
}

function classSummary(classes) {
  if (!classes || typeof classes !== "object") return "not available";
  const entries = Object.entries(classes);
  if (entries.length === 0) return "not available";
  return entries.map(([name, count]) => `${name}: ${count}`).join(", ");
}

function weightOf(breakdown, key) {
  const weights = breakdown && breakdown.weights_used;
  if (!weights || typeof weights !== "object") return null;
  const value = weights[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function componentRow(component, breakdown) {
  const value = breakdown[component.key];
  const weight = weightOf(breakdown, component.weightKey);
  const row = el("span", `comp-row comp-${component.slug}`);
  row.appendChild(el("span", "comp-label", component.label));
  const track = el("span", "bar-track");
  const barValue = typeof value === "number" && Number.isFinite(value) ? value * 100 : 0;
  track.appendChild(el("span", `bar-fill ${widthClass(barValue)}`));
  const suffix = weight === null ? "" : ` · w ${weight.toFixed(2)}`;
  row.appendChild(track);
  row.appendChild(el("span", "comp-value", `${numberOrNA(value, 2)}${suffix}`));
  return row;
}

function breakdownChart(breakdown) {
  const wrap = el("span", "breakdown");
  if (!breakdown || typeof breakdown !== "object") {
    wrap.appendChild(el("span", "muted-block", "Priority breakdown not available"));
    return wrap;
  }
  for (const component of PRIORITY_COMPONENTS) {
    wrap.appendChild(componentRow(component, breakdown));
  }
  const total = el("span", "breakdown-total");
  total.appendChild(el("span", null, "Weighted total"));
  total.appendChild(el("span", "mono", numberOrNA(breakdown.weighted_total, 2)));
  wrap.appendChild(total);
  const staleWeight = weightOf(breakdown, "staleness");
  if (staleWeight !== null && staleWeight > 0) {
    const note = `Includes staleness weight ${staleWeight.toFixed(2)} (no separate component field).`;
    wrap.appendChild(el("span", "breakdown-note", note));
  }
  return wrap;
}

function zoneDetails(props) {
  const box = el("span", "zone-details");
  box.appendChild(metaLine("Affected classes", classSummary(props.affected_classes)));
  const centroid = `${numberOrNA(props.centroid_lat, 5)}, ${numberOrNA(props.centroid_lon, 5)}`;
  box.appendChild(metaLine("Centroid (lat, lon)", centroid));
  const note = props.priority_breakdown && props.priority_breakdown.heuristic_note;
  if (note) box.appendChild(el("span", "detail-note", note));
  return box;
}

function zoneMeta(props) {
  const meta = el("span", "zone-meta");
  meta.appendChild(el("span", null, `${countOrNA(props.detection_count)} detections`));
  meta.appendChild(el("span", null, `Dominant: ${textOrNA(props.dominant_damage_level)}`));
  meta.appendChild(el("span", null, `Radius: ${numberOrNA(props.radius_m, 0)} m`));
  if (props.is_synthetic === true) {
    meta.appendChild(el("span", "badge badge-warning", "synthetic"));
  }
  return meta;
}

function zoneCard(feature, index, selected, onSelect) {
  const props = feature.properties || {};
  const card = el("button", `zone-card${selected ? " is-selected" : ""}`);
  card.type = "button";
  card.setAttribute("aria-pressed", String(selected));
  card.addEventListener("click", () => onSelect(props.zone_id));
  const head = el("span", "zone-card-head");
  head.appendChild(el("span", "zone-rank", `#${index + 1}`));
  head.appendChild(el("span", "zone-id mono", textOrNA(props.zone_id)));
  head.appendChild(tierBadge(props.priority_tier));
  head.appendChild(el("span", "zone-score", `Score ${numberOrNA(props.priority_score, 2)}`));
  card.appendChild(head);
  card.appendChild(zoneMeta(props));
  card.appendChild(breakdownChart(props.priority_breakdown));
  if (selected) card.appendChild(zoneDetails(props));
  const item = el("li", "zone-item");
  item.appendChild(card);
  return item;
}

function scoreOf(feature) {
  const value = feature.properties?.priority_score;
  return typeof value === "number" && Number.isFinite(value) ? value : -1;
}

export function renderPriorities(container, zones, selectedId, onSelect, emptyText) {
  clear(container);
  const features = Array.isArray(zones) ? zones.slice() : [];
  if (features.length === 0) {
    container.appendChild(
      emptyMessage(emptyText || "No incident zones were detected for this job."),
    );
    return;
  }
  features.sort((a, b) => scoreOf(b) - scoreOf(a));
  const list = el("ol", "zone-list");
  features.forEach((feature, index) => {
    const selected = feature.properties?.zone_id === selectedId;
    list.appendChild(zoneCard(feature, index, selected, onSelect));
  });
  container.appendChild(list);
}

function tableHead() {
  const row = el("tr");
  for (const label of ["Zone", "Resource", "Units", "ETA (min)", "Distance (km)", "Rationale"]) {
    row.appendChild(el("th", null, label));
  }
  return row;
}

function zoneCell(assignment, onSelect) {
  const cell = el("td");
  const button = el("button", "link-button mono", textOrNA(assignment.zone_id));
  button.type = "button";
  button.addEventListener("click", () => onSelect(assignment.zone_id));
  cell.appendChild(button);
  return cell;
}

function rationaleCell(assignment) {
  const cell = el("td");
  if (!assignment.rationale) {
    cell.textContent = "not available";
    return cell;
  }
  const details = el("details", "rationale");
  details.appendChild(el("summary", null, "Rationale"));
  details.appendChild(el("p", null, assignment.rationale));
  cell.appendChild(details);
  return cell;
}

function assignmentRow(assignment, selectedId, onSelect) {
  const row = el("tr", assignment.zone_id === selectedId ? "is-selected" : null);
  row.appendChild(zoneCell(assignment, onSelect));
  row.appendChild(el("td", "mono", textOrNA(assignment.resource_id)));
  row.appendChild(el("td", null, countOrNA(assignment.units)));
  row.appendChild(el("td", null, numberOrNA(assignment.eta_minutes, 1)));
  row.appendChild(el("td", null, numberOrNA(assignment.distance_km, 2)));
  row.appendChild(rationaleCell(assignment));
  return row;
}

function assignmentTable(assignments, selectedId, onSelect) {
  const wrap = el("div", "table-wrap");
  const table = el("table", "assignment-table");
  const head = el("thead");
  head.appendChild(tableHead());
  table.appendChild(head);
  const body = el("tbody");
  for (const assignment of assignments) {
    body.appendChild(assignmentRow(assignment, selectedId, onSelect));
  }
  table.appendChild(body);
  wrap.appendChild(table);
  return wrap;
}

function unmetSection(unmet) {
  const section = el("section", "sub-section");
  section.appendChild(el("h3", null, "Unmet needs"));
  if (!Array.isArray(unmet)) {
    section.appendChild(el("p", "muted", "not available"));
    return section;
  }
  if (unmet.length === 0) {
    section.appendChild(el("p", "muted", "No unmet needs reported."));
    return section;
  }
  const list = el("ul", "unmet-list");
  for (const need of unmet) {
    const item = el("li");
    item.appendChild(el("strong", "mono", textOrNA(need.zone_id)));
    item.appendChild(el("span", null, ` · ${textOrNA(need.resource_type)} · units: ${countOrNA(need.units)}`));
    item.appendChild(el("span", "muted", ` — ${textOrNA(need.reason)}`));
    list.appendChild(item);
  }
  section.appendChild(list);
  return section;
}

function notesSection(notes) {
  const section = el("section", "sub-section");
  section.appendChild(el("h3", null, "Planner notes"));
  const list = el("ul", "notes-list");
  for (const note of notes) list.appendChild(el("li", null, textOrNA(note)));
  section.appendChild(list);
  return section;
}

export function renderPlan(container, plan, selectedId, onSelect) {
  clear(container);
  if (!plan || typeof plan !== "object") {
    container.appendChild(emptyMessage("Plan is not available for this job."));
    return;
  }
  const assignments = Array.isArray(plan.assignments) ? plan.assignments : [];
  if (assignments.length === 0) {
    container.appendChild(emptyMessage("No assignments were produced."));
  } else {
    container.appendChild(assignmentTable(assignments, selectedId, onSelect));
  }
  container.appendChild(unmetSection(plan.unmet));
  if (Array.isArray(plan.notes) && plan.notes.length > 0) {
    container.appendChild(notesSection(plan.notes));
  }
}

function formatDuration(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "not available";
  return value >= 1000 ? `${(value / 1000).toFixed(2)} s` : `${value.toFixed(0)} ms`;
}

function stepIndex(value) {
  return typeof value === "number" && Number.isFinite(value) ? value : Infinity;
}

function traceStep(step, order) {
  const item = el("li", "trace-step");
  const head = el("div", "trace-head");
  head.appendChild(el("span", "zone-rank", `Step ${order}`));
  head.appendChild(el("span", "trace-agent", textOrNA(step.agent_name)));
  const tag = step.is_heuristic ? "rule-based" : "LLM";
  head.appendChild(el("span", `badge ${step.is_heuristic ? "tag-rule" : "tag-llm"}`, tag));
  head.appendChild(el("span", "trace-duration", formatDuration(step.duration_ms)));
  item.appendChild(head);
  if (step.action) item.appendChild(el("p", "trace-action", step.action));
  item.appendChild(el("p", "trace-rationale", textOrNA(step.rationale)));
  if (step.input_summary || step.output_summary) {
    const details = el("details", "rationale");
    details.appendChild(el("summary", null, "Input / output"));
    details.appendChild(el("p", null, `Input: ${textOrNA(step.input_summary)}`));
    details.appendChild(el("p", null, `Output: ${textOrNA(step.output_summary)}`));
    item.appendChild(details);
  }
  return item;
}

export function renderTrace(container, trace) {
  clear(container);
  if (!Array.isArray(trace)) {
    container.appendChild(emptyMessage("Agent trace is not available for this job."));
    return;
  }
  if (trace.length === 0) {
    container.appendChild(emptyMessage("No agent steps were recorded."));
    return;
  }
  const steps = trace.slice().sort((a, b) => stepIndex(a.step_index) - stepIndex(b.step_index));
  const list = el("ol", "trace-list");
  steps.forEach((step, index) => list.appendChild(traceStep(step, index + 1)));
  container.appendChild(list);
}

function downloadList(links) {
  if (!Array.isArray(links) || links.length === 0) {
    return emptyMessage("No downloadable artifacts are listed.");
  }
  const list = el("ul", "download-list");
  for (const entry of links) {
    const item = el("li");
    if (entry && entry.href) {
      item.appendChild(link(textOrNA(entry.label), entry.href, entry.download));
    } else {
      item.textContent = `${textOrNA(entry?.label)}: not available`;
    }
    list.appendChild(item);
  }
  return list;
}

function videoBlock(options) {
  const section = el("section", "video-block");
  section.appendChild(el("h3", null, "Annotated video"));
  if (!options.videoAvailable || !options.videoUrl) {
    section.appendChild(el("p", "muted", "Annotated video: not available"));
    return section;
  }
  const video = el("video", "video-player");
  video.controls = true;
  video.preload = "metadata";
  const source = el("source");
  source.src = options.videoUrl;
  source.type = "video/mp4";
  video.appendChild(source);
  section.appendChild(video);
  return section;
}

export function renderDownloads(container, options) {
  clear(container);
  container.appendChild(downloadList(options.links));
  container.appendChild(videoBlock(options));
  if (options.note) container.appendChild(el("p", "muted", options.note));
}

export function initTabs(root) {
  const tabs = Array.from(root.querySelectorAll('[role="tab"]'));
  const panels = tabs.map((tab) => document.getElementById(tab.getAttribute("aria-controls")));

  function activate(index, focus) {
    tabs.forEach((tab, i) => {
      const selected = i === index;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
      if (panels[i]) panels[i].hidden = !selected;
    });
    if (focus) tabs[index].focus();
  }

  function handleKey(event, index) {
    let next = index;
    if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
    else if (event.key === "ArrowLeft") next = (index - 1 + tabs.length) % tabs.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = tabs.length - 1;
    else return;
    event.preventDefault();
    activate(next, true);
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => activate(index, false));
    tab.addEventListener("keydown", (event) => handleKey(event, index));
  });
  activate(0, false);

  return {
    activatePanel(panelId) {
      const index = tabs.findIndex((tab) => tab.getAttribute("aria-controls") === panelId);
      if (index >= 0) activate(index, false);
    },
  };
}
