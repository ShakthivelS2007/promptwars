export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

export function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

export function textOrNA(value) {
  if (value === null || value === undefined || value === "") return "not available";
  return String(value);
}

export function numberOrNA(value, digits = 1) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "not available";
  return value.toFixed(digits);
}

export function countOrNA(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "not available";
  return String(Math.round(value));
}

export function clampPercent(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return null;
  return Math.max(0, Math.min(100, Math.round(value)));
}

export function widthClass(value) {
  const pct = clampPercent(value);
  return pct === null ? "w-0" : `w-${pct}`;
}

export function setWidthClass(node, value) {
  const next = widthClass(value);
  node.className = node.className.replace(/\bw-\d+\b/g, "").trim();
  node.classList.add(next);
}

export function badge(label, className) {
  return el("span", `badge${className ? ` ${className}` : ""}`, label);
}

export function link(label, href, downloadName) {
  const anchor = el("a", null, label);
  anchor.href = href;
  if (downloadName) anchor.setAttribute("download", downloadName);
  return anchor;
}

export function metaLine(label, value) {
  const row = el("span", "meta-line");
  row.appendChild(el("span", "meta-label", label));
  row.appendChild(el("span", "meta-value", textOrNA(value)));
  return row;
}
