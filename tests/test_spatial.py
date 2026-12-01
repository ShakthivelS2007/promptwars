"""Tests for app.core.spatial and app.core.geomath."""

from __future__ import annotations

import math
from pathlib import Path

import networkx as nx
import pytest
from app.core import spatial
from app.core.damage import DamageLevel
from app.core.geomath import buffer_point_m, haversine_m
from app.core.spatial import Detection, Facility
from shapely.geometry import LineString

DEG_100M = 0.0009  # ~100 m of latitude


def det(lat, lon, cls="person", track=None, level=None, conf=0.9) -> Detection:
    return Detection(lat, lon, cls, conf, track, level)


# ------------------------------------------------------------------ geomath


def test_haversine_one_degree_of_latitude():
    assert float(haversine_m(0.0, 0.0, 1.0, 0.0)) == pytest.approx(111_195.0, rel=1e-3)


def test_haversine_is_zero_for_same_point_and_vectorised():
    out = haversine_m([10.0, 10.0], [20.0, 20.0], [10.0, 10.0], [20.0, 20.1])
    assert out[0] == 0.0 and out[1] > 0.0


def test_buffer_point_radius_is_metric_at_latitude():
    disc = buffer_point_m(78.0, 60.0, 100.0)
    east = disc.bounds[2]
    assert float(haversine_m(60.0, 78.0, 60.0, east)) == pytest.approx(100.0, rel=0.02)


# ------------------------------------------------------------------ detections and zones


def test_dedupe_merges_track_and_keeps_untracked():
    merged = spatial.dedupe_tracks(
        [det(10.0, 20.0, track=1), det(10.0002, 20.0002, track=1, conf=0.5), det(11.0, 21.0)]
    )
    assert len(merged) == 2
    tracked = next(d for d in merged if d.track_id == 1)
    assert (tracked.lat, tracked.lon) == pytest.approx((10.0001, 20.0001))
    assert tracked.confidence == 0.9


def test_dedupe_keeps_worst_damage_level():
    group = [
        det(10, 20, "building", 7, DamageLevel.MINOR),
        det(10, 20, "building", 7, DamageLevel.DESTROYED),
        det(10, 20, "building", 7, None),
    ]
    (merged,) = spatial.dedupe_tracks(group)
    assert merged.damage_level is DamageLevel.DESTROYED


def test_same_track_id_different_classes_are_not_merged():
    assert len(spatial.dedupe_tracks([det(1, 1, "person", 3), det(1, 1, "car", 3)])) == 2


def test_clusters_split_by_distance_and_counts_are_right():
    dets = [
        det(10.0, 20.0, "person"),
        det(10.0 + 0.0004, 20.0, "person"),  # ~44 m away: same zone at eps 75 m
        det(10.0, 20.0001, "car"),
        det(10.01, 20.01, "building", level=DamageLevel.MAJOR),  # ~1.5 km away
        det(10.01, 20.0101, "building", level=DamageLevel.DESTROYED),
    ]
    zones = spatial.build_zones(dets, eps_m=75.0)
    assert len(zones) == 2
    first, second = zones
    assert (first.n_people, first.n_vehicles, first.n_buildings) == (2, 1, 0)
    assert (second.n_people, second.n_buildings) == (0, 2)
    assert second.mean_severity == pytest.approx((2 / 3 + 1.0) / 2)
    assert first.mean_severity == 0.0


def test_cluster_eps_boundary():
    pair = [det(10.0, 20.0), det(10.0 + 2 * DEG_100M, 20.0)]  # ~200 m apart
    assert len(spatial.build_zones(pair, eps_m=75.0)) == 2
    assert len(spatial.build_zones(pair, eps_m=250.0)) == 1


def test_min_samples_drops_isolated_noise():
    dets = [det(10.0, 20.0), det(10.0001, 20.0), det(12.0, 22.0)]
    zones = spatial.build_zones(dets, eps_m=75.0, min_samples=2)
    assert len(zones) == 1 and zones[0].detection_indices == (0, 1)


def test_zone_footprint_contains_its_detections():
    (zone,) = spatial.build_zones([det(10.0, 20.0), det(10.0004, 20.0004)], eps_m=100.0)
    assert zone.footprint.contains(spatial.MultiPoint([(20.0, 10.0), (20.0004, 10.0004)]))


def test_build_zones_empty_and_non_finite():
    assert spatial.build_zones([]) == []
    with pytest.raises(ValueError):
        spatial.build_zones([det(math.nan, 20.0)])


# ------------------------------------------------------------------ facilities


FACILITIES = [
    Facility("h1", "City Hospital", "hospital", 10.0, 20.0),
    Facility("s1", "Hill School", "school", 10.0, 20.005),
    Facility("h2", "Far Hospital", "hospital", 11.0, 21.0),
]


def test_nearest_facility_overall_and_by_kind():
    near, dist = spatial.nearest_facility(10.0, 20.004, FACILITIES)
    assert near.facility_id == "s1" and dist < 150.0
    hospital, _ = spatial.nearest_facility(10.0, 20.004, FACILITIES, kind="hospital")
    assert hospital.facility_id == "h1"
    assert spatial.nearest_facility(10.0, 20.0, FACILITIES, kind="shelter") is None


def test_facilities_within_radius_and_kinds():
    found = spatial.facilities_within(10.0, 20.0, FACILITIES, 1000.0)
    assert {f.facility_id for f in found} == {"h1", "s1"}
    only_schools = spatial.facilities_within(
        10.0, 20.0, FACILITIES, 1000.0, kinds=frozenset({"school"})
    )
    assert [f.facility_id for f in only_schools] == ["s1"]
    assert spatial.facilities_within(10.0, 20.0, [], 1000.0) == []


# ------------------------------------------------------------------ road network
#
#   D(.0005,0) ----------- E(.0005,.002)       bypass above the main road
#   |                          |
#   A(0,0) --- B(0,.001) --- C(0,.002)         main road along the bottom (A-B-C)
#
NODES = {
    "A": (0.0, 0.0),
    "B": (0.0, 0.001),
    "C": (0.0, 0.002),
    "D": (0.0005, 0.0),
    "E": (0.0005, 0.002),
}
EDGES = [("A", "B"), ("B", "C"), ("A", "D"), ("D", "E"), ("E", "C")]


def build_graph() -> nx.Graph:
    graph = nx.Graph()
    for name, (lat, lon) in NODES.items():
        graph.add_node(name, x=lon, y=lat)
    for u, v in EDGES:
        (lat1, lon1), (lat2, lon2) = NODES[u], NODES[v]
        length = float(haversine_m(lat1, lon1, lat2, lon2))
        graph.add_edge(u, v, length=length, geometry=LineString([(lon1, lat1), (lon2, lat2)]))
    return graph


def write_osmnx_style_graphml(graph: nx.Graph, path: Path) -> None:
    """Mimic OSMnx: MultiDiGraph with every attribute stored as text."""
    out = nx.MultiDiGraph()
    for node, data in graph.nodes(data=True):
        out.add_node(node, x=str(data["x"]), y=str(data["y"]))
    for u, v, data in graph.edges(data=True):
        out.add_edge(u, v, length=str(data["length"]), geometry=data["geometry"].wkt)
        out.add_edge(
            v, u, length=str(data["length"] + 50.0)
        )  # slower parallel direction, no geometry
    nx.write_graphml(out, path)


def test_load_road_graph_casts_types_and_keeps_shortest_parallel_edge(tmp_path):
    source = build_graph()
    path = tmp_path / "roads.graphml"
    write_osmnx_style_graphml(source, path)
    loaded = spatial.load_road_graph(path)
    assert isinstance(loaded.nodes["A"]["x"], float)
    assert loaded.edges["A", "B"]["length"] == pytest.approx(source.edges["A", "B"]["length"])
    assert isinstance(loaded.edges["A", "B"]["geometry"], LineString)


def test_node_index_nearest_and_snap_distance():
    node, snap = spatial.NodeIndex(build_graph()).nearest(0.0, 0.00105)
    assert node == "B" and snap == pytest.approx(5.5, abs=0.5)


def test_shortest_route_uses_main_road_and_oriented_polyline():
    graph = build_graph()
    route = spatial.shortest_route(graph, spatial.NodeIndex(graph), (0.0, 0.0), (0.0, 0.002))
    assert route.nodes == ("A", "B", "C")
    assert route.length_m == pytest.approx(222.4, abs=1.0)
    assert route.eta_min == pytest.approx(route.length_m / 1000 / 30 * 60)
    assert route.polyline[0] == (0.0, 0.0) and route.polyline[-1] == (0.0, 0.002)
    lons = [lon for _, lon in route.polyline]
    assert lons == sorted(lons)  # no reversed segments


def test_route_is_none_when_off_network_or_disconnected():
    graph = build_graph()
    index = spatial.NodeIndex(graph)
    assert spatial.shortest_route(graph, index, (0.0, 0.0), (5.0, 5.0)) is None
    cut = spatial.remove_blocked(graph, {("A", "B"), ("A", "D")})
    assert spatial.shortest_route(cut, index, (0.0, 0.0), (0.0, 0.002)) is None


def test_remove_blocked_does_not_mutate_original():
    graph = build_graph()
    spatial.remove_blocked(graph, {("A", "B")})
    assert graph.has_edge("A", "B")


def test_access_unblocked_has_no_detour():
    graph = build_graph()
    access = spatial.assess_access(
        graph, graph, spatial.NodeIndex(graph), {"base": (0.0, 0.0)}, 0.0, 0.002
    )
    assert access.reachable and access.best_base_id == "base"
    assert access.detour_ratio == pytest.approx(1.0) and access.inaccessibility == 0.0


def test_access_detour_scales_inaccessibility():
    graph = build_graph()
    open_graph = spatial.remove_blocked(graph, {("A", "B")})
    access = spatial.assess_access(
        graph, open_graph, spatial.NodeIndex(graph), {"base": (0.0, 0.0)}, 0.0, 0.002
    )
    assert access.route.nodes == ("A", "D", "E", "C")
    assert access.detour_ratio == pytest.approx(1.5, abs=0.02)
    assert access.inaccessibility == pytest.approx(0.5, abs=0.02)


def test_access_cut_off_is_fully_inaccessible():
    graph = build_graph()
    open_graph = spatial.remove_blocked(graph, {("B", "C"), ("E", "C")})
    access = spatial.assess_access(
        graph, open_graph, spatial.NodeIndex(graph), {"base": (0.0, 0.0)}, 0.0, 0.002
    )
    assert not access.reachable and access.route is None and access.inaccessibility == 1.0


def test_access_picks_the_nearer_base():
    graph = build_graph()
    bases = {"far": (0.0, 0.0), "near": (0.0, 0.001)}
    access = spatial.assess_access(graph, graph, spatial.NodeIndex(graph), bases, 0.0, 0.002)
    assert access.best_base_id == "near"
