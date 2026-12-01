"""Tests for app.core.damage."""

from __future__ import annotations

import math

import numpy as np
import pytest
from app.core import damage
from app.core.damage import BuildingInput, DamageLevel
from app.core.geomath import M_PER_DEG_LAT
from shapely.geometry import LineString, Polygon, box


def square(x0: float = 0.0, y0: float = 0.0, size: float = 1.0) -> Polygon:
    return box(x0, y0, x0 + size, y0 + size)


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0, DamageLevel.NONE),
        (0.149, DamageLevel.NONE),
        (0.15, DamageLevel.MINOR),
        (0.4, DamageLevel.MAJOR),
        (0.69, DamageLevel.MAJOR),
        (0.7, DamageLevel.DESTROYED),
        (1.0, DamageLevel.DESTROYED),
    ],
)
def test_classify_boundaries(score, expected):
    assert damage.classify(score) is expected


@pytest.mark.parametrize("bad", [(0.5, 0.4, 0.7), (0.0, 0.4, 0.7), (0.1, 0.4, 1.0)])
def test_classify_rejects_bad_thresholds(bad):
    with pytest.raises(ValueError):
        damage.classify(0.5, bad)


def test_half_flooded_building_is_major_with_overlap_only_method():
    hazard = box(0.0, 0.0, 0.5, 1.0)
    (result,) = damage.assess_buildings([BuildingInput("b1", square())], [hazard])
    assert result.overlap_ratio == pytest.approx(0.5)
    assert result.level is DamageLevel.MAJOR
    assert result.method == damage.METHOD_OVERLAP_ONLY


def test_building_outside_hazard_is_undamaged():
    (result,) = damage.assess_buildings([BuildingInput("b1", square())], [square(5.0, 5.0)])
    assert result.level is DamageLevel.NONE and result.score == 0.0


def test_no_hazards_gives_no_damage():
    (result,) = damage.assess_buildings([BuildingInput("b1", square())], [])
    assert result.level is DamageLevel.NONE


def test_change_evidence_is_blended_and_labelled():
    building = BuildingInput("b1", square(), change_score=1.0)
    (result,) = damage.assess_buildings([building], [])
    assert result.score == pytest.approx(0.4)  # 0.4 / (0.6 + 0.4) with zero overlap
    assert result.level is DamageLevel.MAJOR
    assert result.method == damage.METHOD_OVERLAP_CHANGE


def test_degenerate_zero_area_footprint_does_not_crash():
    (result,) = damage.assess_buildings([BuildingInput("b1", Polygon())], [square()])
    assert result.overlap_ratio == 0.0


def test_empty_building_list():
    assert damage.assess_buildings([], [square()]) == []


def test_mean_abs_change_extremes_and_shape_check():
    black = np.zeros((4, 4, 3), dtype=np.uint8)
    white = np.full((4, 4, 3), 255, dtype=np.uint8)
    assert damage.mean_abs_change(black, black) == 0.0
    assert damage.mean_abs_change(black, white) == 1.0
    with pytest.raises(ValueError):
        damage.mean_abs_change(black, white[:2])


def test_blocked_roads_by_hazard_polygon_and_debris_point():
    roads = {
        "through_flood": LineString([(0.0, 0.5), (2.0, 0.5)]),
        "clear": LineString([(5.0, 5.0), (6.0, 5.0)]),
        "near_debris": LineString([(10.0, 10.0), (10.0, 10.001)]),
    }
    blocked = damage.find_blocked_roads(
        roads, [square(0.5, 0.0)], debris_points=[(10.00005, 10.0005)]
    )
    assert blocked == {"through_flood", "near_debris"}


def test_debris_radius_is_metric():
    road = {"r": LineString([(10.0, 10.0), (10.0, 10.001)])}
    lat = 10.0005
    lon = 10.0 + 33.0 / (M_PER_DEG_LAT * math.cos(math.radians(lat)))  # ~33 m east of the road
    assert damage.find_blocked_roads(road, [], [(lon, lat)], debris_radius_m=10.0) == set()
    assert damage.find_blocked_roads(road, [], [(lon, lat)], debris_radius_m=50.0) == {"r"}


def test_find_blocked_roads_with_no_blockers_or_roads():
    assert damage.find_blocked_roads({}, [square()]) == set()
    assert damage.find_blocked_roads({"r": LineString([(0, 0), (1, 1)])}, []) == set()
