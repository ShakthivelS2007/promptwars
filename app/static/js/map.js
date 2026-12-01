import {
  MAP_CENTER,
  MAP_ZOOM,
  ROUTE_COLORS,
  TILE_URL,
  classRadius,
  damageColor,
  facilityColor,
  tierColor,
} from "./config.js";
import { countOrNA, el, metaLine, numberOrNA, textOrNA } from "./dom.js";

const TIERS = new Set(["critical", "high", "moderate", "low"]);

function featuresOf(collection) {
  return collection && Array.isArray(collection.features) ? collection.features : [];
}

function isLatLon(point) {
  return Array.isArray(point) && Number.isFinite(point[0]) && Number.isFinite(point[1]);
}

function isLonLat(point) {
  return Array.isArray(point) && Number.isFinite(point[0]) && Number.isFinite(point[1]);
}

function tierSlug(value) {
  const key = String(value || "").toLowerCase();
  return TIERS.has(key) ? key : "unknown";
}

function zoneStyle(props, selected) {
  const color = tierColor(props.priority_tier);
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

function classSummary(affectedClasses) {
  if (!affectedClasses || typeof affectedClasses !== "object") return "not available";
  const entries = Object.entries(affectedClasses);
  if (entries.length === 0) return "not available";
  return entries.map(([name, count]) => `${name}: ${count}`).join(", ");
}

function zonePopup(props) {
  const box = el("div", "popup");
  box.appendChild(el("h3", "popup-title", `Zone ${textOrNA(props.zone_id)}`));
  const tier = el(
    "span",
    `badge tier-${tierSlug(props.priority_tier)}`,
    `Tier: ${textOrNA(props.priority_tier)}`,
  );
  box.appendChild(tier);
  box.appendChild(metaLine("Priority score", numberOrNA(props.priority_score, 2)));
  box.appendChild(metaLine("Detections", countOrNA(props.detection_count)));
  box.appendChild(metaLine("Dominant damage", textOrNA(props.dominant_damage_level)));
  box.appendChild(metaLine("Affected classes", classSummary(props.affected_classes)));
  const centroid = `${numberOrNA(props.centroid_lat, 5)}, ${numberOrNA(props.centroid_lon, 5)}`;
  box.appendChild(metaLine("Centroid (lat, lon)", centroid));
  const note = props.priority_breakdown && props.priority_breakdown.heuristic_note;
  if (note) box.appendChild(el("p", "popup-note", note));
  return box;
}

function detectionPopup(props) {
  const box = el("div", "popup");
  box.appendChild(el("h3", "popup-title", textOrNA(props.object_class)));
  box.appendChild(el("span", "badge badge-muted", `Damage: ${textOrNA(props.damage_level)}`));
  box.appendChild(metaLine("Confidence", numberOrNA(props.confidence, 2)));
  box.appendChild(metaLine("Track", countOrNA(props.track_id)));
  box.appendChild(metaLine("Frame", countOrNA(props.frame_index)));
  box.appendChild(metaLine("Timestamp", textOrNA(props.timestamp_utc)));
  return box;
}

function facilityPopup(props) {
  const box = el("div", "popup");
  box.appendChild(el("h3", "popup-title", textOrNA(props.name)));
  box.appendChild(el("span", "badge badge-muted", `Kind: ${textOrNA(props.kind)}`));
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
    this.L.tileLayer(TILE_URL, {
      maxZoom: 19,
      attribution: "&copy; OpenStreetMap contributors",
    }).addTo(this.map);
    this.groups = {
      zones: this.L.layerGroup().addTo(this.map),
      routes: this.L.layerGroup().addTo(this.map),
      facilities: this.L.layerGroup().addTo(this.map),
      detections: this.L.layerGroup().addTo(this.map),
    };
    this.zoneLayers = new Map();
    this.routeLayers = [];
    this.selectedId = null;
    this.stats = { zones: 0, detections: 0, mapped: 0, facilities: 0, routes: 0 };
  }

  render(data) {
    this.clearGroups();
    this.zoneLayers.clear();
    this.routeLayers.length = 0;
    const zones = featuresOf(data.zones);
    this.renderZones(zones);
    this.renderRoutes(data.plan);
    this.renderFacilities(data.facilities);
    const mapped = this.renderDetections(data.detections);
    this.stats = {
      zones: zones.length,
      detections: featuresOf(data.detections).length,
      mapped,
      facilities: featuresOf(data.facilities).length,
      routes: this.routeLayers.length,
    };
    this.setSelectedZone(this.selectedId);
    this.fitDataBounds();
    return { ...this.stats };
  }

  renderZones(features) {
    for (const feature of features) {
      const layer = this.buildZoneLayer(feature);
      if (!layer) continue;
      const props = feature.properties || {};
      layer.bindPopup(zonePopup(props));
      if (props.zone_id) {
        this.zoneLayers.set(props.zone_id, { layer, props });
        layer.on("click", () => this.onZoneSelect(props.zone_id));
      }
      this.groups.zones.addLayer(layer);
    }
  }

  buildZoneLayer(feature) {
    const geometry = feature.geometry || {};
    const props = feature.properties || {};
    const style = zoneStyle(props, false);
    if (geometry.type === "Polygon") {
      const ring = (geometry.coordinates?.[0] || []).filter(isLonLat);
      if (ring.length < 4) return null;
      return this.L.polygon(ring.map(([lon, lat]) => [lat, lon]), style);
    }
    if (geometry.type === "Point") {
      const [lon, lat] = geometry.coordinates || [];
      if (!Number.isFinite(lon) || !Number.isFinite(lat)) return null;
      const radius = Number.isFinite(props.radius_m) && props.radius_m > 0 ? props.radius_m : null;
      if (radius) return this.L.circle([lat, lon], { ...style, radius });
      return this.L.circleMarker([lat, lon], { ...style, radius: 8 });
    }
    return null;
  }

  renderRoutes(plan) {
    const assignments = plan && Array.isArray(plan.assignments) ? plan.assignments : [];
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

  renderFacilities(collection) {
    for (const feature of featuresOf(collection)) {
      const [lon, lat] = feature.geometry?.coordinates || [];
      if (!Number.isFinite(lon) || !Number.isFinite(lat)) continue;
      const props = feature.properties || {};
      const color = facilityColor(props.kind);
      const marker = this.L.circleMarker([lat, lon], {
        radius: 6,
        color,
        weight: 2,
        fillColor: color,
        fillOpacity: 0.35,
        dashArray: "3 3",
      });
      marker.bindPopup(facilityPopup(props));
      this.groups.facilities.addLayer(marker);
    }
  }

  renderDetections(collection) {
    let mapped = 0;
    for (const feature of featuresOf(collection)) {
      const [lon, lat] = feature.geometry?.coordinates || [];
      if (!Number.isFinite(lon) || !Number.isFinite(lat)) continue;
      const props = feature.properties || {};
      const marker = this.L.circleMarker([lat, lon], {
        radius: classRadius(props.object_class),
        color: "#0b1220",
        weight: 2,
        fillColor: damageColor(props.damage_level),
        fillOpacity: 0.9,
      });
      marker.bindPopup(detectionPopup(props));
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
