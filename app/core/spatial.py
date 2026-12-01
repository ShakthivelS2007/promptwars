"""Spatial reasoning: incident zones, facilities, road network and accessibility.

* Detections are de-duplicated per track, then clustered (DBSCAN, haversine) into zones.
* The road network is a pre-downloaded OSMnx GraphML loaded ONCE from disk (never
  fetched at request time) and simplified to an undirected weighted graph, so
  one-way restrictions are ignored (emergency vehicles may contraflow).
* Accessibility compares the best base->zone route on the full graph with the
  route after blocked edges are removed.

Coordinates are (lat, lon) in function arguments, (lon, lat) inside shapely objects.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np
from shapely import wkt
from shapely.geometry import LineString, MultiPoint
from shapely.geometry.base import BaseGeometry
from sklearn.cluster import DBSCAN
from sklearn.neighbors import BallTree

from app.core.damage import SEVERITY, DamageLevel
from app.core.geomath import EARTH_RADIUS_M, buffer_geometry_m, haversine_m

PERSON = "person"
BUILDING = "building"
VEHICLE_CLASSES = frozenset({"vehicle", "car", "truck", "bus", "boat"})

DEFAULT_CLUSTER_EPS_M = 75.0
DEFAULT_MIN_SAMPLES = 1  # 1 => every detection belongs to a zone (no noise points)
HULL_BUFFER_M = 20.0
DEFAULT_SPEED_KMH = 30.0
MAX_SNAP_M = 1000.0  # points further than this from any road node get no route
DETOUR_SATURATION = 1.0  # +100% distance vs the unblocked route => inaccessibility 1.0
M_PER_KM = 1000.0
MIN_PER_HOUR = 60.0


@dataclass(frozen=True)
class Detection:
    """A georeferenced detection (one frame, or one merged track)."""

    lat: float
    lon: float
    object_class: str
    confidence: float = 1.0
    track_id: int | None = None
    damage_level: DamageLevel | None = None  # buildings only


@dataclass(frozen=True)
class Zone:
    """An incident zone: a spatial cluster of detections."""

    zone_id: int
    lat: float
    lon: float
    detection_indices: tuple[int, ...]
    n_people: int
    n_vehicles: int
    n_buildings: int
    damage_counts: Mapping[DamageLevel, int] = field(default_factory=dict)
    footprint: BaseGeometry | None = None

    @property
    def mean_severity(self) -> float:
        """Mean damage severity (0-1) over buildings that have a damage level."""
        total = sum(self.damage_counts.values())
        if total == 0:
            return 0.0
        return sum(SEVERITY[level] * n for level, n in self.damage_counts.items()) / total


@dataclass(frozen=True)
class Facility:
    """A critical facility (hospital, shelter, school, fire station...)."""

    facility_id: str
    name: str
    kind: str
    lat: float
    lon: float


@dataclass(frozen=True)
class Route:
    """A road route; ``polyline`` is a tuple of (lat, lon)."""

    nodes: tuple[Hashable, ...]
    length_m: float
    eta_min: float
    polyline: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class Accessibility:
    """How well a zone can be reached from the available bases."""

    reachable: bool
    best_base_id: str | None
    route: Route | None
    detour_ratio: float | None  # blocked-network length / full-network length
    inaccessibility: float  # 0 = fully accessible, 1 = cut off or doubled distance


# ----------------------------------------------------------------------------- detections


def _merge_track(group: Sequence[Detection]) -> Detection:
    levels = [d.damage_level for d in group if d.damage_level is not None]
    worst = max(levels, key=SEVERITY.__getitem__) if levels else None
    return Detection(
        lat=float(np.mean([d.lat for d in group])),
        lon=float(np.mean([d.lon for d in group])),
        object_class=group[0].object_class,
        confidence=max(d.confidence for d in group),
        track_id=group[0].track_id,
        damage_level=worst,
    )


def dedupe_tracks(detections: Sequence[Detection]) -> list[Detection]:
    """Merge detections sharing (class, track_id) into one at their mean position.

    Counts each tracked object once and averages out per-frame georeferencing noise.
    Detections without a track_id are kept as they are.
    """
    groups: dict[tuple[str, int], list[Detection]] = {}
    singles: list[Detection] = []
    for det in detections:
        if det.track_id is None:
            singles.append(det)
        else:
            groups.setdefault((det.object_class, det.track_id), []).append(det)
    return [_merge_track(g) for g in groups.values()] + singles


def _make_zone(
    zone_id: int, members: list[Detection], indices: tuple[int, ...], hull_buffer_m: float
) -> Zone:
    lat = float(np.mean([d.lat for d in members]))
    lon = float(np.mean([d.lon for d in members]))
    classes = Counter(d.object_class for d in members)
    damage = Counter(
        d.damage_level for d in members if d.object_class == BUILDING and d.damage_level
    )
    hull = MultiPoint([(d.lon, d.lat) for d in members]).convex_hull
    return Zone(
        zone_id=zone_id,
        lat=lat,
        lon=lon,
        detection_indices=indices,
        n_people=classes[PERSON],
        n_vehicles=sum(n for cls, n in classes.items() if cls in VEHICLE_CLASSES),
        n_buildings=classes[BUILDING],
        damage_counts=dict(damage),
        footprint=buffer_geometry_m(hull, hull_buffer_m, lat),
    )


def build_zones(
    detections: Sequence[Detection],
    *,
    eps_m: float = DEFAULT_CLUSTER_EPS_M,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    hull_buffer_m: float = HULL_BUFFER_M,
) -> list[Zone]:
    """Cluster detections into incident zones (DBSCAN on haversine distance).

    With ``min_samples > 1`` isolated detections are dropped as noise. Call
    ``dedupe_tracks`` first so each tracked object is counted once.
    """
    if not detections:
        return []
    coords = np.radians([[d.lat, d.lon] for d in detections])
    if not np.all(np.isfinite(coords)):
        raise ValueError("detections must have finite lat/lon (drop invalid georeferences first)")
    labels = DBSCAN(
        eps=eps_m / EARTH_RADIUS_M,
        min_samples=min_samples,
        metric="haversine",
        algorithm="ball_tree",
    ).fit_predict(coords)
    zones = []
    for label in sorted(set(labels.tolist()) - {-1}):
        idx = tuple(int(i) for i in np.flatnonzero(labels == label))
        zones.append(_make_zone(int(label), [detections[i] for i in idx], idx, hull_buffer_m))
    return zones


# ----------------------------------------------------------------------------- facilities


def nearest_facility(
    lat: float, lon: float, facilities: Sequence[Facility], kind: str | None = None
) -> tuple[Facility, float] | None:
    """Nearest facility (optionally of one kind) and its straight-line distance in metres."""
    pool = [f for f in facilities if kind is None or f.kind == kind]
    if not pool:
        return None
    dist = haversine_m(lat, lon, [f.lat for f in pool], [f.lon for f in pool])
    best = int(np.argmin(dist))
    return pool[best], float(dist[best])


def facilities_within(
    lat: float,
    lon: float,
    facilities: Sequence[Facility],
    radius_m: float,
    kinds: frozenset[str] | None = None,
) -> list[Facility]:
    """Facilities within ``radius_m`` metres, optionally restricted to ``kinds``."""
    pool = [f for f in facilities if kinds is None or f.kind in kinds]
    if not pool:
        return []
    dist = haversine_m(lat, lon, [f.lat for f in pool], [f.lon for f in pool])
    return [f for f, d in zip(pool, dist, strict=True) if d <= radius_m]


# ----------------------------------------------------------------------------- road network


def load_road_graph(path: Path) -> nx.Graph:
    """Load an OSMnx GraphML into an undirected graph with float x, y, length.

    GraphML stores every attribute as text, so numbers are cast here. Parallel
    edges keep the shortest. Edge ``geometry`` (WKT) is parsed when present,
    otherwise a straight segment between the end nodes is used.
    """
    raw = nx.read_graphml(path)
    graph = nx.Graph()
    for node, data in raw.nodes(data=True):
        graph.add_node(node, x=float(data["x"]), y=float(data["y"]))
    for u, v, data in raw.edges(data=True):
        length = float(data["length"])
        known = graph.get_edge_data(u, v)
        if known is not None and known["length"] <= length:
            continue
        geometry = (
            wkt.loads(data["geometry"])
            if data.get("geometry")
            else LineString(
                [
                    (graph.nodes[u]["x"], graph.nodes[u]["y"]),
                    (graph.nodes[v]["x"], graph.nodes[v]["y"]),
                ]
            )
        )
        graph.add_edge(u, v, length=length, geometry=geometry)
    return graph


def edge_geometries(graph: nx.Graph) -> dict[tuple[Hashable, Hashable], LineString]:
    """Map each edge (u, v) to its LineString in (lon, lat), for blocked-road tests."""
    return {(u, v): data["geometry"] for u, v, data in graph.edges(data=True)}


def remove_blocked(graph: nx.Graph, blocked: set[tuple[Hashable, Hashable]]) -> nx.Graph:
    """Copy of ``graph`` without the blocked edges (the input graph is not modified)."""
    open_graph = graph.copy()
    open_graph.remove_edges_from(blocked)
    return open_graph


class NodeIndex:
    """Nearest road-node lookup (haversine BallTree), built once per graph."""

    def __init__(self, graph: nx.Graph) -> None:
        self._nodes = list(graph.nodes)
        coords = np.radians([[graph.nodes[n]["y"], graph.nodes[n]["x"]] for n in self._nodes])
        self._tree = BallTree(coords, metric="haversine")

    def nearest(self, lat: float, lon: float) -> tuple[Hashable, float]:
        """Return (node, snap distance in metres)."""
        dist, idx = self._tree.query(np.radians([[lat, lon]]), k=1)
        return self._nodes[int(idx[0][0])], float(dist[0][0]) * EARTH_RADIUS_M


def _oriented_coords(graph: nx.Graph, a: Hashable, b: Hashable) -> list[tuple[float, float]]:
    """(lat, lon) points of edge a->b, reversed if the stored geometry runs b->a."""
    coords = [(y, x) for x, y in graph.edges[a, b]["geometry"].coords]
    start = (graph.nodes[a]["y"], graph.nodes[a]["x"])
    if haversine_m(*start, *coords[0]) > haversine_m(*start, *coords[-1]):
        coords.reverse()
    return coords


def shortest_route(
    graph: nx.Graph,
    index: NodeIndex,
    origin: tuple[float, float],
    destination: tuple[float, float],
    *,
    speed_kmh: float = DEFAULT_SPEED_KMH,
    max_snap_m: float = MAX_SNAP_M,
) -> Route | None:
    """Shortest road route between two (lat, lon) points, or None if none exists.

    Returns None when either end is more than ``max_snap_m`` from the network or
    the endpoints are disconnected. Length/ETA include the straight-line snap legs.
    """
    start, snap_a = index.nearest(*origin)
    goal, snap_b = index.nearest(*destination)
    if max(snap_a, snap_b) > max_snap_m:
        return None
    try:
        nodes = nx.shortest_path(graph, start, goal, weight="length")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None
    graph_m = sum(graph.edges[a, b]["length"] for a, b in itertools.pairwise(nodes))
    polyline: list[tuple[float, float]] = [origin]
    for a, b in itertools.pairwise(nodes):
        polyline.extend(_oriented_coords(graph, a, b))
    polyline.append(destination)
    total_m = graph_m + snap_a + snap_b
    eta = total_m / M_PER_KM / speed_kmh * MIN_PER_HOUR
    return Route(tuple(nodes), total_m, eta, tuple(polyline))


def _best_route(
    graph: nx.Graph,
    index: NodeIndex,
    bases: Mapping[str, tuple[float, float]],
    target: tuple[float, float],
    speed_kmh: float,
) -> tuple[str, Route] | None:
    options = [
        (bid, shortest_route(graph, index, pos, target, speed_kmh=speed_kmh))
        for bid, pos in bases.items()
    ]
    found = [(bid, r) for bid, r in options if r is not None]
    return min(found, key=lambda item: item[1].length_m) if found else None


def assess_access(
    full_graph: nx.Graph,
    open_graph: nx.Graph,
    index: NodeIndex,
    bases: Mapping[str, tuple[float, float]],
    zone_lat: float,
    zone_lon: float,
    *,
    speed_kmh: float = DEFAULT_SPEED_KMH,
    detour_saturation: float = DETOUR_SATURATION,
) -> Accessibility:
    """Zone accessibility from the nearest reachable base on the unblocked network.

    ``bases`` maps base id -> (lat, lon). inaccessibility = 1.0 if no base can
    reach the zone, else clip((open_len / full_len - 1) / detour_saturation, 0, 1).
    """
    target = (zone_lat, zone_lon)
    open_best = _best_route(open_graph, index, bases, target, speed_kmh)
    if open_best is None:
        return Accessibility(False, None, None, None, 1.0)
    base_id, route = open_best
    full_best = _best_route(full_graph, index, bases, target, speed_kmh)
    ratio = (
        route.length_m / full_best[1].length_m if full_best and full_best[1].length_m > 0 else 1.0
    )
    score = float(np.clip((ratio - 1.0) / detour_saturation, 0.0, 1.0))
    return Accessibility(True, base_id, route, ratio, score)
