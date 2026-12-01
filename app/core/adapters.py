"""Adapters between the pure core modules and ``app.schemas``.

The core modules (georef, damage, spatial, priority) use their own small
dataclasses and enums. This module is the only place that translates between
them and the Pydantic schemas, so neither side has to change.

Conventions used here (check them if you change the core modules):
  * Points passed to or returned from the road-graph functions are
    ``(lat, lon)``; shapely geometry uses ``(lon, lat)``.
  * ``Telemetry.heading_deg`` is the compass heading used as georef yaw, and
    ``Telemetry.altitude_m`` must be height above ground level.
  * Core damage levels map to schema levels as none->none, minor->minor,
    major->severe, destroyed->critical. ``moderate`` has no core equivalent;
    going the other way it is treated as ``major`` (the cautious choice).
"""

import logging
import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import networkx as nx
import numpy as np

from app.core import damage, geomath, georef, priority, spatial
from app.core.planner import LatLon, RouteFn, RoutePath
from app.schemas import (
    CameraIntrinsics,
    DamageLevel,
    Detection,
    IncidentZone,
    PriorityBreakdown,
    PriorityTier,
    Telemetry,
)

logger = logging.getLogger(__name__)

MIN_TELEMETRY_ROWS = 2
PRIORITY_SCORE_SCALE = 100.0
ROAD_ROUTE_SOURCE = "road_graph"
M_PER_KM = 1000.0
DEFAULT_TIER_THRESHOLDS = (0.25, 0.5, 0.75)

_CORE_FROM_SCHEMA = {
    DamageLevel.NONE: "none",
    DamageLevel.MINOR: "minor",
    DamageLevel.MODERATE: "major",
    DamageLevel.SEVERE: "major",
    DamageLevel.CRITICAL: "destroyed",
}
_SCHEMA_FROM_CORE = {
    "none": DamageLevel.NONE,
    "minor": DamageLevel.MINOR,
    "major": DamageLevel.SEVERE,
    "destroyed": DamageLevel.CRITICAL,
}
_CORE_SEVERITY = {"none": 0.0, "minor": 1 / 3, "major": 2 / 3, "destroyed": 1.0}


def to_utc(ts: datetime) -> datetime:
    """Treat naive datetimes as UTC so subtraction never mixes the two."""
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts


def core_level(level: DamageLevel) -> damage.DamageLevel:
    """Schema damage level -> core damage level."""
    return damage.DamageLevel(_CORE_FROM_SCHEMA[level])


def schema_level(level: damage.DamageLevel) -> DamageLevel:
    """Core damage level -> schema damage level."""
    return _SCHEMA_FROM_CORE[str(level.value)]


def zone_label(core_zone_id: int) -> str:
    """Schema zone id for a core zone id."""
    return f"Z{core_zone_id}"


def _build_track(
    telemetry: Sequence[Telemetry],
) -> tuple[georef.TelemetryTrack, datetime]:
    """Build a georef telemetry track; times are seconds from the first row."""
    rows = sorted(telemetry, key=lambda r: to_utc(r.timestamp_utc))
    if len(rows) < MIN_TELEMETRY_ROWS:
        raise ValueError(f"need at least {MIN_TELEMETRY_ROWS} telemetry rows")
    t0 = to_utc(rows[0].timestamp_utc)
    times = [(to_utc(r.timestamp_utc) - t0).total_seconds() for r in rows]
    track = georef.build_track(
        times,
        [r.lat for r in rows],
        [r.lon for r in rows],
        [r.altitude_m for r in rows],
        [r.heading_deg for r in rows],
        [r.pitch_deg for r in rows],
        [r.roll_deg for r in rows],
    )
    return track, t0


def georeference_detections(
    detections: Sequence[Detection],
    telemetry: Sequence[Telemetry],
    intrinsics: CameraIntrinsics,
    *,
    min_depression_deg: float = 1.0,
    max_range_m: float = 5000.0,
) -> list[Detection]:
    """Fill lat/lon from the bbox bottom-centre; invalid rays stay unlocated."""
    if not detections:
        return []
    track, t0 = _build_track(telemetry)
    times = np.array([(to_utc(d.timestamp_utc) - t0).total_seconds() for d in detections])
    pose = georef.interpolate_pose(track, times)
    pixels = np.array([[(d.bbox[0] + d.bbox[2]) / 2.0, d.bbox[3]] for d in detections], dtype=float)
    camera = georef.Intrinsics(
        fx=intrinsics.fx,
        fy=intrinsics.fy,
        cx=intrinsics.cx,
        cy=intrinsics.cy,
        k1=0.0,
        k2=0.0,
    )
    ground = georef.pixels_to_ground(
        pixels,
        camera,
        pose,
        min_depression_deg=min_depression_deg,
        max_range_m=max_range_m,
    )
    located: list[Detection] = []
    for det, lat, lon, ok in zip(detections, ground.lat, ground.lon, ground.valid, strict=True):
        if ok and math.isfinite(lat) and math.isfinite(lon):
            located.append(det.model_copy(update={"lat": float(lat), "lon": float(lon)}))
        else:
            located.append(det)
    return located


def _is_class(det: Detection, names: frozenset[str]) -> bool:
    return det.object_class.lower() in names


def to_core_detections(
    detections: Sequence[Detection], building_classes: frozenset[str]
) -> list[spatial.Detection]:
    """Convert located detections; only buildings carry a damage level."""
    converted: list[spatial.Detection] = []
    for det in detections:
        if det.lat is None or det.lon is None:
            continue
        level = core_level(det.damage_level) if _is_class(det, building_classes) else None
        converted.append(
            spatial.Detection(
                lat=det.lat,
                lon=det.lon,
                object_class=det.object_class,
                confidence=det.confidence,
                track_id=det.track_id,
                damage_level=level,
            )
        )
    return converted


def building_inputs(
    detections: Sequence[Detection], building_classes: frozenset[str], radius_m: float
) -> list[damage.BuildingInput]:
    """Approximate each building as a small circle around its detection point."""
    return [
        damage.BuildingInput(
            building_id=i,
            footprint=geomath.buffer_point_m(det.lon, det.lat, radius_m),
            confidence=det.confidence,
            change_score=None,
        )
        for i, det in enumerate(detections)
        if _is_class(det, building_classes) and det.lat is not None and det.lon is not None
    ]


def debris_hazards(
    detections: Sequence[Detection], debris_classes: frozenset[str], radius_m: float
) -> list[object]:
    """Turn debris detections into small hazard areas around each point."""
    return [
        geomath.buffer_point_m(det.lon, det.lat, radius_m)
        for det in detections
        if _is_class(det, debris_classes) and det.lat is not None and det.lon is not None
    ]


def apply_assessments(
    detections: Sequence[Detection], assessments: Sequence[damage.DamageAssessment]
) -> list[Detection]:
    """Write assessed damage levels back onto the matching detections."""
    levels = {int(a.building_id): schema_level(a.level) for a in assessments}
    return [
        det.model_copy(update={"damage_level": levels[i]}) if i in levels else det
        for i, det in enumerate(detections)
    ]


def mean_severity(zone: spatial.Zone) -> float:
    """Mean building severity in [0, 1] from the zone's damage counts."""
    total = sum(zone.damage_counts.values())
    if total == 0:
        return 0.0
    weighted = sum(_CORE_SEVERITY[str(level.value)] * n for level, n in zone.damage_counts.items())
    return weighted / total


def dominant_schema_level(zone: spatial.Zone) -> DamageLevel:
    """Most frequent damaged level in the zone (ties go to the more severe)."""
    damaged = {
        str(level.value): n
        for level, n in zone.damage_counts.items()
        if n > 0 and str(level.value) != "none"
    }
    if not damaged:
        return DamageLevel.NONE
    top = max(damaged, key=lambda name: (damaged[name], _CORE_SEVERITY[name]))
    return _SCHEMA_FROM_CORE[top]


def tier_for_score(
    score: float, thresholds: tuple[float, float, float] = DEFAULT_TIER_THRESHOLDS
) -> PriorityTier:
    """Map a 0-1 priority score to a tier using hand-set thresholds."""
    low, mid, high = thresholds
    if score < low:
        return PriorityTier.LOW
    if score < mid:
        return PriorityTier.MODERATE
    if score < high:
        return PriorityTier.HIGH
    return PriorityTier.CRITICAL


def _unit(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def breakdown_from_score(score: priority.PriorityScore) -> PriorityBreakdown:
    """Map the core factor breakdown onto the schema's breakdown model."""
    factors = score.factors
    note = (
        "Hand-set weights, not tuned. Data staleness is included in the total "
        "and in weights_used but has no separate field. " + priority.explain(score)
    )
    return PriorityBreakdown(
        severity_score=_unit(factors["severity"].normalised),
        density_score=_unit(factors["people"].normalised),
        vulnerability_score=_unit(factors["vulnerable"].normalised),
        accessibility_penalty=_unit(factors["inaccessibility"].normalised),
        weighted_total=_unit(score.score / PRIORITY_SCORE_SCALE),
        weights_used={name: float(f.weight) for name, f in factors.items()},
        heuristic_note=note,
    )


def zone_polygon(zone: spatial.Zone) -> list[LatLon]:
    """Zone outline as (lat, lon) points; empty if there is no polygon."""
    exterior = getattr(zone.footprint, "exterior", None)
    if exterior is None:
        return []
    return [(float(c[1]), float(c[0])) for c in exterior.coords]


def zone_radius_m(zone: spatial.Zone, polygon: Sequence[LatLon]) -> float:
    """Largest distance from the zone centre to its outline, in metres."""
    if not polygon:
        return 0.0
    lats = np.array([p[0] for p in polygon])
    lons = np.array([p[1] for p in polygon])
    return float(np.max(geomath.haversine_m(zone.lat, zone.lon, lats, lons)))


def build_incident_zone(
    zone: spatial.Zone,
    score: priority.PriorityScore,
    class_counts: Mapping[str, int],
    thresholds: tuple[float, float, float],
    is_synthetic: bool,
) -> IncidentZone:
    """Assemble the schema IncidentZone for one scored core zone."""
    unit_score = _unit(score.score / PRIORITY_SCORE_SCALE)
    polygon = zone_polygon(zone)
    return IncidentZone(
        zone_id=zone_label(zone.zone_id),
        centroid_lat=zone.lat,
        centroid_lon=zone.lon,
        radius_m=zone_radius_m(zone, polygon),
        polygon_coords=polygon,
        detection_count=max(1, sum(class_counts.values())),
        dominant_damage_level=dominant_schema_level(zone),
        affected_classes=dict(class_counts),
        priority_score=unit_score,
        priority_tier=tier_for_score(unit_score, thresholds),
        priority_breakdown=breakdown_from_score(score),
        is_synthetic=is_synthetic,
    )


@dataclass(frozen=True)
class RoadNetwork:
    """A loaded road graph with its node index and edge geometries."""

    graph: nx.Graph
    index: spatial.NodeIndex
    edges: Mapping[tuple[Hashable, Hashable], object]

    @classmethod
    def from_graph(cls, graph: nx.Graph) -> "RoadNetwork":
        """Index a graph loaded with ``spatial.load_road_graph``."""
        return cls(graph, spatial.NodeIndex(graph), spatial.edge_geometries(graph))


def orient_lat_lon(polyline: Sequence[Sequence[float]], reference: LatLon) -> tuple[LatLon, ...]:
    """Return the polyline as (lat, lon), flipping it if it came as (lon, lat).

    The first point of a route lies near its origin, so whichever ordering puts
    it closest to the known (lat, lon) reference is the right one.
    """
    if not polyline:
        return ()
    a, b = polyline[0][0], polyline[0][1]
    direct = (a - reference[0]) ** 2 + (b - reference[1]) ** 2
    swapped = (b - reference[0]) ** 2 + (a - reference[1]) ** 2
    if swapped < direct:
        return tuple((float(p[1]), float(p[0])) for p in polyline)
    return tuple((float(p[0]), float(p[1])) for p in polyline)


def make_route_fn(
    network: RoadNetwork, open_graph: nx.Graph, speed_kmh: float, max_snap_m: float
) -> RouteFn:
    """Build the planner's ``route_fn`` over the graph with blocked roads removed."""

    def route_fn(origin: LatLon, dest: LatLon) -> RoutePath | None:
        route = spatial.shortest_route(
            open_graph,
            network.index,
            origin,
            dest,
            speed_kmh=speed_kmh,
            max_snap_m=max_snap_m,
        )
        if route is None:
            return None
        points = orient_lat_lon(route.polyline, origin)
        return RoutePath(points, route.length_m / M_PER_KM, ROAD_ROUTE_SOURCE)

    return route_fn
