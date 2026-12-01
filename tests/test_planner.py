"""Tests for app/core/planner.py."""

import random

import pytest
from app.core.planner import (
    PlannerConfig,
    RoutePath,
    compute_demand,
    haversine_km,
    plan_response,
)
from app.schemas import (
    DamageLevel,
    IncidentZone,
    PriorityBreakdown,
    PriorityTier,
    Resource,
    ResourceStatus,
    ResourceType,
)

BASE = (13.0000, 80.2200)
KM_PER_DEG_LAT = 111.19


def make_zone(
    zone_id: str = "Z1",
    score: float = 0.8,
    tier: PriorityTier = PriorityTier.HIGH,
    damage: DamageLevel = DamageLevel.SEVERE,
    classes: dict[str, int] | None = None,
    lat_offset_km: float = 5.0,
) -> IncidentZone:
    breakdown = PriorityBreakdown(
        severity_score=0.5,
        density_score=0.5,
        vulnerability_score=0.5,
        accessibility_penalty=0.0,
        weighted_total=score,
        weights_used={"severity": 1.0},
        heuristic_note="test",
    )
    return IncidentZone(
        zone_id=zone_id,
        centroid_lat=BASE[0] + lat_offset_km / KM_PER_DEG_LAT,
        centroid_lon=BASE[1],
        radius_m=100.0,
        detection_count=3,
        dominant_damage_level=damage,
        affected_classes={"person": 6} if classes is None else classes,
        priority_score=score,
        priority_tier=tier,
        priority_breakdown=breakdown,
    )


def make_resource(
    rid: str,
    rtype: ResourceType = ResourceType.MEDICAL,
    units: int = 2,
    lat_offset_km: float = 0.0,
    status: ResourceStatus = ResourceStatus.AVAILABLE,
    speed: float = 30.0,
) -> Resource:
    return Resource(
        resource_id=rid,
        name=f"Team {rid}",
        resource_type=rtype,
        lat=BASE[0] + lat_offset_km / KM_PER_DEG_LAT,
        lon=BASE[1],
        capacity=4,
        available_units=units,
        speed_kmh=speed,
        status=status,
    )


def only_people(n: int) -> dict[str, int]:
    return {"person": n}


def test_demand_scales_with_people_and_is_capped() -> None:
    cfg = PlannerConfig()
    demand = compute_demand(make_zone(classes=only_people(11)), cfg)
    assert demand[ResourceType.MEDICAL] == 3  # ceil(11 / 5)
    assert demand[ResourceType.RESCUE] == 2  # ceil(11 / 8)
    assert demand[ResourceType.SHELTER] == 1  # 11 >= 10 people
    big = compute_demand(make_zone(classes=only_people(500)), cfg)
    assert big[ResourceType.MEDICAL] == cfg.max_units_per_type


def test_no_people_means_no_medical_demand() -> None:
    zone = make_zone(classes={"building": 4}, damage=DamageLevel.MINOR)
    demand = compute_demand(zone, PlannerConfig())
    assert ResourceType.MEDICAL not in demand
    assert ResourceType.ENGINEERING not in demand  # damage below threshold


def test_engineering_needed_for_damaged_buildings() -> None:
    zone = make_zone(classes={"building": 9}, damage=DamageLevel.SEVERE)
    assert compute_demand(zone, PlannerConfig())[ResourceType.ENGINEERING] == 3


def test_flood_only_zone_needs_rescue_in_high_tier() -> None:
    zone = make_zone(classes={"flooded_area": 1})
    assert compute_demand(zone, PlannerConfig())[ResourceType.RESCUE] == 1


def test_assignment_matches_schema_and_eta_math() -> None:
    zone = make_zone(classes=only_people(3), tier=PriorityTier.MODERATE)
    resource = make_resource("M1", speed=30.0, lat_offset_km=0.0)
    result = plan_response([zone], [resource])
    assignment = result.assignments[0]
    assert len(assignment.route) >= 2
    expected_km = haversine_km(BASE, (zone.centroid_lat, zone.centroid_lon)) * 1.3
    assert assignment.distance_km == pytest.approx(expected_km, abs=0.001)
    assert assignment.eta_minutes == pytest.approx(expected_km / 30.0 * 60, abs=0.1)
    assert assignment.priority_score == zone.priority_score


def test_never_exceeds_available_units() -> None:
    rng = random.Random(7)
    zones = [
        make_zone(
            f"Z{i}",
            score=rng.random(),
            classes=only_people(rng.randint(1, 40)),
            lat_offset_km=rng.uniform(1, 9),
        )
        for i in range(12)
    ]
    resources = [
        make_resource(
            f"M{i}", ResourceType.MEDICAL, units=rng.randint(1, 3), lat_offset_km=rng.uniform(0, 8)
        )
        for i in range(4)
    ]
    result = plan_response(zones, resources)
    used: dict[str, int] = {}
    for assignment in result.assignments:
        used[assignment.resource_id] = (
            used.get(assignment.resource_id, 0) + result.units[assignment.assignment_id]
        )
    for resource in resources:
        assert used.get(resource.resource_id, 0) <= resource.available_units


def test_higher_priority_zone_is_served_first_when_scarce() -> None:
    urgent = make_zone("URGENT", score=0.9, classes=only_people(5))
    minor = make_zone("MINOR", score=0.2, tier=PriorityTier.LOW, classes=only_people(5))
    resource = make_resource("M1", units=1)
    result = plan_response([minor, urgent], [resource])
    assert [a.zone_id for a in result.assignments] == ["URGENT"]
    assert any(u.zone_id == "MINOR" for u in result.unmet)


def test_nearest_resource_by_eta_is_chosen() -> None:
    zone = make_zone(classes=only_people(3), lat_offset_km=5.0)
    near = make_resource("NEAR", lat_offset_km=4.0)
    far = make_resource("FAR", lat_offset_km=0.0)
    result = plan_response([zone], [far, near])
    assert result.assignments[0].resource_id == "NEAR"


def test_unavailable_resources_are_ignored() -> None:
    zone = make_zone(classes=only_people(3))
    resources = [
        make_resource("BUSY", status=ResourceStatus.BUSY),
        make_resource("OFFLINE", status=ResourceStatus.OFFLINE),
        make_resource("EMPTY", units=0),
    ]
    result = plan_response([zone], resources)
    assert result.assignments == ()
    assert result.unmet


def test_unmet_demand_reports_remaining_units() -> None:
    zone = make_zone(classes=only_people(20))  # needs 4 medical
    result = plan_response([zone], [make_resource("M1", units=1)])
    medical = [u for u in result.unmet if u.resource_type == ResourceType.MEDICAL]
    assert medical[0].units == 3


def test_route_fn_result_is_used_and_labelled() -> None:
    zone = make_zone(classes=only_people(3))
    road = RoutePath(((13.0, 80.22), (13.02, 80.22), (13.04, 80.22)), 6.0, "road_graph")
    result = plan_response([zone], [make_resource("M1")], route_fn=lambda a, b: road)
    assignment = result.assignments[0]
    assert assignment.distance_km == 6.0
    assert len(assignment.route) == 3
    assert "road_graph" in assignment.rationale


def test_missing_road_route_falls_back_and_says_so() -> None:
    zone = make_zone(classes=only_people(3))
    result = plan_response([zone], [make_resource("M1")], route_fn=lambda a, b: None)
    assert "straight-line estimate" in result.assignments[0].rationale


def test_fallback_can_be_disabled() -> None:
    zone = make_zone(classes=only_people(3))
    cfg = PlannerConfig(allow_straight_line_fallback=False)
    result = plan_response([zone], [make_resource("M1")], None, cfg)
    assert result.assignments == ()
    assert result.unmet


def test_route_fn_exception_does_not_crash_planning() -> None:
    def broken(origin, dest):
        raise RuntimeError("no path")

    zone = make_zone(classes=only_people(3))
    result = plan_response([zone], [make_resource("M1")], route_fn=broken)
    assert len(result.assignments) >= 1


def test_max_eta_excludes_slow_resources() -> None:
    zone = make_zone(classes=only_people(3), lat_offset_km=20.0)
    cfg = PlannerConfig(max_eta_minutes=10.0)
    result = plan_response([zone], [make_resource("M1")], None, cfg)
    assert result.assignments == ()
    assert "beyond" in result.unmet[0].reason


def test_plan_is_deterministic_and_does_not_mutate_inputs() -> None:
    zones = [make_zone("Z1", 0.7), make_zone("Z2", 0.7)]
    resources = [make_resource("M1", units=1), make_resource("M2", units=1)]
    first = plan_response(zones, resources)
    second = plan_response(zones, resources)
    assert [a.assignment_id for a in first.assignments] == [
        a.assignment_id for a in second.assignments
    ]
    assert all(r.available_units == 1 for r in resources)


def test_duplicate_resource_ids_are_rejected() -> None:
    dupes = [make_resource("M1"), make_resource("M1")]
    with pytest.raises(ValueError, match="unique"):
        plan_response([make_zone()], dupes)
