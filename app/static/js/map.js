import {
  MAP_CENTER,
  MAP_ZOOM,
  ROUTE_COLORS,
  TILE_ATTRIBUTION,
  TILE_URLS,
  classRadius,
  damageColor,
  tierColor,
} from "./config.js";
import { countOrNA, el, metaLine, numberOrNA, textOrNA } from "./dom.js";

const TIERS = new Set(["critical", "high", "moderate", "low"]);

function isLatLon(point) {
  return Array.isArray(point) && Number.isFinite(point[0]) && Number.isFinite(point[1]);
}

function tierSlug(value) {
  const key = String(value || "").toLowerCase();
  return TIERS.has(key) ? key : "unknown";
}

function zoneStyle(zone, selected) {
  const color = tierColor(zone.priority_tier);
  return {
    color,
    weight: selected ? 5 : 2,
    opacity: 1,
    fillColor: color,
    fillOpacity: selected ? 0.45 : 0.18,
  };
}

function routeStyle(hasSelection, matches) {
  if (!hasSelection) return { weight: 4, opacity: 0.85 };
  return { weight: matches ? 7 : 3, opacity: matches ? 1 : 0.15 };
}

function classSummary(classes) {
  if (!classes || typeof classes !== "object") return "not available";
  const entries = Object.entries(classes);
  if (entries.length === 0) return "not available";
  return entries.map(([name, count]) => `${name}: ${count}`).join(", ");
}

function zonePopup(zone) {
  const box = el("div", "popup");
  box.appendChild(el("h3", "popup-title", `Zone ${textOrNA(zone.zone_id)}`));
  const tier = el(
    "span",
    `badge tier-${tierSlug(zone.priority_tier)}`,
    `Tier: ${textOrNA(zone.priority_tier)}`,
  );
  box.appendChild(tier);
  box.appendChild(metaLine("Priority score", numberOrNA(zone.priority_score, 2)));
  box.appendChild(metaLine("Detections", countOrNA(zone.detection_count)));
  box.appendChild(metaLine("Dominant damage", textOrNA(zone.dominant_damage_level)));
  box.appendChild(metaLine("Affected classes", classSummary(zone.affected_classes)));
  const centroid = `${numberOrNA(zone.centroid_lat, 5)}, ${numberOrNA(zone.centroid_lon, 5)}`;
  box.appendChild(metaLine("Centroid (lat, lon)", centroid));
  const note = zone.priority_breakdown && zone.priority_breakdown.heuristic_note;
  if (note) box.appendChild(el("p", "popup-note", note));
  return box;
}

function detectionPopup(det) {
  const box = el("div", "popup");
  box.appendChild(el("h3", "popup-title", textOrNA(det.object_class)));
  box.appendChild(el("span", "badge badge-muted", `Damage: ${textOrNA(det.damage_level)}`));
  box.appendChild(metaLine("Confidence", numberOrNA(det.confidence, 2)));
  box.appendChild(metaLine("Track", countOrNA(det.track_id)));
  box.appendChild(metaLine("Frame", countOrNA(det.frame_index)));
  box.appendChild(metaLine("Timestamp", textOrNA(det.timestamp_utc)));
  return box;
}

function routePopup(assignment) {
  const box = el("div", "popup");
  box.appendChild(el("h3", "popup-title", textOrNA(assignment.assignment_id)));
  box.appendChild(metaLine("Zone", textOrNA(assignment.zone_id)));
  box.appendChild(metaLine("Resource", textOrNA(assignment.resource_id)));
  box.appendChild(metaLine("Units", countOrNA(assignment.units)));
  box.appendChild(metaLine("ETA (min)", numberOrNA(assignment.eta_minutes, 1)));
  box.appendChild(metaLine("Distance (km)", numberOrNA(assignment.distance_km, 2)));
  if (assignment.rationale) box.appendChild(el("p", "popup-note", assignment.rationale));
  return box;
}

export class MapView {
  constructor(container, onZoneSelect) {
    if (!window.L) throw new Error("Leaflet failed to load from the CDN.");
    this.L = window.L;
    this.onZoneSelect = onZoneSelect;
    this.map = this.L.map(container, { center: MAP_CENTER, zoom: MAP_ZOOM });
    this.tileLayer = null;
    const tryTileLayer = (index) => {
      if (index >= TILE_URLS.length) {
        console.warn("All map tile sources failed; zones/detections still render.");
        return;
      }
      const layer = this.L.tileLayer(TILE_URLS[index], {
        maxZoom: 19,
        attribution: TILE_ATTRIBUTION,
      });
      layer.on("tileerror", (event) => {
        const coord = event.coords
          ? `z${event.coords.z}/x${event.coords.x}/y${event.coords.y}`
          : "unknown";
        console.warn(`Map tile source ${index} failed at ${coord}; trying next.`);
        if (this.tileLayer === layer) {
          this.map.removeLayer(layer);
          tryTileLayer(index + 1);
        }
      });
      layer.addTo(this.map);
      this.tileLayer = layer;
    };
    tryTileLayer(0);
    this.groups = {
      zones: this.L.layerGroup().addTo(this.map),
      routes: this.L.layerGroup().addTo(this.map),
      detections: this.L.layerGroup().addTo(this.map),
    };
    this.zoneLayers = new Map();
    this.routeLayers = [];
    this.selectedId = null;
    this.stats = { zones: 0, detections: 0, mapped: 0, routes: 0 };
  }

  render(data) {
    this.clearGroups();
    this.zoneLayers.clear();
    this.routeLayers.length = 0;
    const zones = Array.isArray(data.zones) ? data.zones : [];
    this.renderZones(zones);
    this.renderRoutes(Array.isArray(data.assignments) ? data.assignments : []);
    const mapped = this.renderDetections(Array.isArray(data.detections) ? data.detections : []);
    this.stats = {
      zones: zones.length,
      detections: Array.isArray(data.detections) ? data.detections.length : 0,
      mapped,
      routes: this.routeLayers.length,
    };
    this.setSelectedZone(this.selectedId);
    this.fitDataBounds();
    return { ...this.stats };
  }

  renderZones(zones) {
    for (const zone of zones) {
      const layer = this.buildZoneLayer(zone);
      if (!layer) continue;
      layer.bindPopup(zonePopup(zone));
      if (zone.zone_id) {
        this.zoneLayers.set(zone.zone_id, { layer, props: zone });
        layer.on("click", () => this.onZoneSelect(zone.zone_id));
      }
      this.groups.zones.addLayer(layer);
    }
  }

  buildZoneLayer(zone) {
    const style = zoneStyle(zone, false);
    const polygon = Array.isArray(zone.polygon_coords) && zone.polygon_coords.length >= 4
      ? zone.polygon_coords.filter(isLatLon)
      : null;
    if (polygon) {
      return this.L.polygon(polygon, style);
    }
    const lat = zone.centroid_lat;
    const lon = zone.centroid_lon;
    if (Number.isFinite(lat) && Number.isFinite(lon)) {
      const radius = Number.isFinite(zone.radius_m) && zone.radius_m > 0 ? zone.radius_m : null;
      if (radius) return this.L.circle([lat, lon], { ...style, radius });
      return this.L.circleMarker([lat, lon], { ...style, radius: 8 });
    }
    return null;
  }

  renderRoutes(assignments) {
    assignments.forEach((assignment, index) => {
      const points = (assignment.route || []).filter(isLatLon);
      if (points.length < 2) return;
      const layer = this.L.polyline(points, {
        color: ROUTE_COLORS[index % ROUTE_COLORS.length],
        weight: 4,
        opacity: 0.85,
        dashArray: index % 2 === 0 ? null : "8 6",
      });
      layer.bindPopup(routePopup(assignment));
      this.groups.routes.addLayer(layer);
      this.routeLayers.push({ layer, assignment });
    });
  }

  renderDetections(detections) {
    let mapped = 0;
    for (const det of detections) {
      const lat = det.lat;
      const lon = det.lon;
      if (!Number.isFinite(lat) || !Number.isFinite(lon)) continue;
      const marker = this.L.circleMarker([lat, lon], {
        radius: classRadius(det.object_class),
        color: "#0b1220",
        weight: 2,
        fillColor: damageColor(det.damage_level),
        fillOpacity: 0.9,
      });
      marker.bindPopup(detectionPopup(det));
      this.groups.detections.addLayer(marker);
      mapped += 1;
    }
    return mapped;
  }

  setSelectedZone(zoneId) {
    this.selectedId = zoneId || null;
    for (const [id, entry] of this.zoneLayers) {
      const selected = id === this.selectedId;
      entry.layer.setStyle(zoneStyle(entry.props, selected));
      if (selected) entry.layer.bringToFront();
    }
    for (const item of this.routeLayers) {
      const matches = Boolean(this.selectedId) && item.assignment.zone_id === this.selectedId;
      item.layer.setStyle(routeStyle(Boolean(this.selectedId), matches));
      if (matches) item.layer.bringToFront();
    }
  }

  fitDataBounds() {
    const bounds = this.L.latLngBounds([]);
    for (const group of Object.values(this.groups)) {
      group.eachLayer((layer) => {
        if (typeof layer.getBounds === "function") bounds.extend(layer.getBounds());
        else if (typeof layer.getLatLng === "function") bounds.extend(layer.getLatLng());
      });
    }
    if (bounds.isValid()) this.map.fitBounds(bounds, { padding: [28, 28], maxZoom: 17 });
    else this.map.setView(MAP_CENTER, MAP_ZOOM);
  }

  clearGroups() {
    for (const group of Object.values(this.groups)) group.clearLayers();
  }

  getStats() {
    return { ...this.stats };
  }
}
