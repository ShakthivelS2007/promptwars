export const MAP_CENTER = [12.9784, 80.2185];
export const MAP_ZOOM = 15;
export const POLL_INTERVAL_MS = 1500;
export const GEOREF_THRESHOLD_M = 10;
export const TILE_URLS = [
  "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
  "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
];
export const TILE_ATTRIBUTION = "&copy; OpenStreetMap contributors &copy; CARTO";
export const TILE_URL = TILE_URLS[0];

export const TIER_COLORS = {
  critical: "#dc2626",
  high: "#f97316",
  moderate: "#eab308",
  low: "#22c55e",
};

export const DAMAGE_COLORS = {
  critical: "#dc2626",
  severe: "#f97316",
  moderate: "#eab308",
  minor: "#38bdf8",
  none: "#94a3b8",
};

export const FACILITY_COLORS = {
  hospital: "#f472b6",
  shelter: "#22d3ee",
  fire_station: "#eab308",
};

export const CLASS_RADIUS = {
  person: 6,
  building: 7,
  flood: 9,
  flood_area: 9,
  debris: 6,
  vehicle: 6,
};

export const ROUTE_COLORS = [
  "#38bdf8",
  "#a78bfa",
  "#f472b6",
  "#34d399",
  "#fbbf24",
  "#fb7185",
  "#60a5fa",
  "#c084fc",
];

export const PRIORITY_COMPONENTS = [
  { key: "severity_score", weightKey: "severity", label: "Severity", slug: "severity" },
  { key: "density_score", weightKey: "people", label: "Density", slug: "density" },
  {
    key: "vulnerability_score",
    weightKey: "vulnerable",
    label: "Vulnerability",
    slug: "vulnerability",
  },
  {
    key: "accessibility_penalty",
    weightKey: "inaccessibility",
    label: "Accessibility penalty",
    slug: "accessibility",
  },
];

export const FIXTURE_FILES = ["status", "zones", "plan", "detections", "trace"];

export function tierColor(tier) {
  return TIER_COLORS[String(tier || "").toLowerCase()] || "#94a3b8";
}

export function damageColor(level) {
  return DAMAGE_COLORS[String(level || "").toLowerCase()] || DAMAGE_COLORS.none;
}

export function facilityColor(kind) {
  return FACILITY_COLORS[String(kind || "").toLowerCase()] || "#e2e8f0";
}

export function classRadius(objectClass) {
  return CLASS_RADIUS[String(objectClass || "").toLowerCase()] || 6;
}
