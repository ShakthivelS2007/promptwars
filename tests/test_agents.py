"""Tests for loaders, agents and the orchestrator."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from app.agents.base import PipelineState, RuleNarrator, StageReport
from app.agents.image_agent import align_timestamps
from app.agents.orchestrator import (
    AgentFailure,
    plan_json,
    run_pipeline,
    zones_geojson,
)
from app.agents.planner_agent import verify_capacity
from app.core.loaders import (
    intrinsics_from_fov,
    load_facilities,
    load_resources,
    load_telemetry_csv,
)
from app.core.planner import PlanResult
from app.schemas import (
    Assignment,
    DamageLevel,
    Detection,
    Resource,
    ResourceType,
    Telemetry,
)

T0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC)
CENTRE = (12.9784, 80.2185)
HEADER = "frame_index,timestamp_utc,lat,lon,altitude_m,heading_deg,pitch_deg,roll_deg,yaw_deg"


def make_detection(i: int, cls: str = "person", at: datetime = T0) -> Detection:
    return Detection(
        object_class=cls,
        track_id=i,
        confidence=0.9,
        bbox=(0.0, 0.0, 10.0, 10.0),
        frame_index=i,
        timestamp_utc=at,
        lat=CENTRE[0] + i * 0.00005,
        lon=CENTRE[1],
        damage_level=DamageLevel.NONE,
    )


def make_resource(rid: str, rtype: ResourceType, units: int) -> Resource:
    return Resource(
        resource_id=rid,
        name=f"Team {rid}",
        resource_type=rtype,
        lat=CENTRE[0] + 0.01,
        lon=CENTRE[1],
        capacity=5,
        available_units=units,
        speed_kmh=40.0,
    )


def test_telemetry_csv_loads_and_reports_bad_rows(tmp_path: Path) -> None:
    good = tmp_path / "t.csv"
    good.write_text(f"{HEADER}\n0,2026-12-01T10:00:00Z,12.97,80.21,50,45,-90,0,45\n")
    assert load_telemetry_csv(good)[0].altitude_m == 50.0
    bad = tmp_path / "bad.csv"
    bad.write_text(f"{HEADER}\n0,2026-12-01T10:00:00Z,12.97,80.21,-5,45,-90,0,45\n")
    with pytest.raises(ValueError, match="line 2"):
        load_telemetry_csv(bad)


def test_resources_loader_accepts_synthetic_flag(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    path.write_text(
        json.dumps(
            [
                {
                    "resource_id": "R1",
                    "name": "Team",
                    "resource_type": "rescue",
                    "lat": 12.97,
                    "lon": 80.21,
                    "capacity": 5,
                    "available_units": 3,
                    "speed_kmh": 40.0,
                    "is_synthetic": True,
                }
            ]
        )
    )
    assert load_resources(path)[0].available_units == 3


def test_facilities_loader_uses_lon_lat_and_skips_unknown_kinds(tmp_path: Path) -> None:
    def feature(kind: str) -> dict:
        return {
            "type": "Feature",
            "properties": {"name": "X", "kind": kind},
            "geometry": {"type": "Point", "coordinates": [80.2, 12.9]},
        }

    path = tmp_path / "f.geojson"
    path.write_text(json.dumps({"features": [feature("hospital"), feature("casino")]}))
    facilities = load_facilities(path)
    assert len(facilities) == 1
    assert (facilities[0].lat, facilities[0].lon) == (12.9, 80.2)


def test_oversized_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "big.json"
    path.write_text(" " * 5_000_001)
    with pytest.raises(ValueError, match="larger"):
        load_resources(path)


def test_intrinsics_from_fov_centres_principal_point() -> None:
    cam = intrinsics_from_fov(1280, 720, 90.0)
    assert cam.cx == 640.0 and cam.cy == 360.0
    assert cam.fx == pytest.approx(640.0)


def test_align_timestamps_shifts_only_when_no_overlap() -> None:
    tel = [
        Telemetry(
            frame_index=i,
            timestamp_utc=T0 + timedelta(seconds=i),
            lat=12.97,
            lon=80.21,
            altitude_m=50.0,
        )
        for i in range(5)
    ]
    inside, shift = align_timestamps([make_detection(0, at=T0)], tel, 1.0)
    assert shift == 0.0 and inside[0].timestamp_utc == T0
    later = T0 + timedelta(days=3)
    moved, shift = align_timestamps([make_detection(0, at=later)], tel, 1.0)
    assert shift == pytest.approx(-3 * 86400) and moved[0].timestamp_utc == T0


def test_pipeline_end_to_end_without_road_graph() -> None:
    state = PipelineState(
        job_id="J1",
        detections=[make_detection(i) for i in range(6)],
        resources=[
            make_resource("MED", ResourceType.MEDICAL, 2),
            make_resource("RES", ResourceType.RESCUE, 3),
        ],
    )
    result = run_pipeline(state)
    assert [t.agent_name for t in result.traces] == [
        "ImageInterpretationAgent",
        "DamageAnalysisAgent",
        "SpatialReasoningAgent",
        "PrioritisationAgent",
        "ResponsePlannerAgent",
    ]
    assert result.zones and result.assignments
    used: dict[str, int] = {}
    for a in result.assignments:
        used[a.resource_id] = used.get(a.resource_id, 0) + result.units[a.assignment_id]
    assert used["MED"] <= 2 and used["RES"] <= 3
    assert any("No road graph" in n for n in result.notes)
    assert all(t.is_heuristic for t in result.traces)


def test_pipeline_with_no_located_detections_returns_empty_plan() -> None:
    det = make_detection(0).model_copy(update={"lat": None, "lon": None})
    state = PipelineState(job_id="J2", detections=[det], resources=[])
    result = run_pipeline(state)
    assert result.zones == () and result.assignments == ()
    assert any("could not be located" in n for n in result.notes)


class FlakyAgent:
    name = "Flaky"

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    def run(self, state: PipelineState, narrator: RuleNarrator) -> StageReport:
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("boom with secret detail")
        return StageReport("act", "in", "out", "why")


def test_agent_is_retried_once_then_succeeds() -> None:
    agent = FlakyAgent(failures=1)
    state = PipelineState(job_id="J3", detections=[], resources=[])
    result = run_pipeline(state, agents=(agent,))
    assert agent.calls == 2 and len(result.traces) == 1


def test_second_failure_raises_sanitised_error() -> None:
    state = PipelineState(job_id="J4", detections=[], resources=[])
    with pytest.raises(AgentFailure) as err:
        run_pipeline(state, agents=(FlakyAgent(failures=5),))
    assert "secret" not in str(err.value)


def test_verify_capacity_catches_overdrawn_resource() -> None:
    resource = make_resource("MED", ResourceType.MEDICAL, 1)
    assignment = Assignment(
        assignment_id="A1",
        zone_id="Z1",
        resource_id="MED",
        route=[(12.9, 80.2), (12.91, 80.2)],
        distance_km=1.0,
        eta_minutes=2.0,
        priority_score=0.5,
        rationale="test",
    )
    plan = PlanResult((assignment,), (), {"A1": 2})
    with pytest.raises(ValueError, match="over-allocates"):
        verify_capacity(plan, [resource])


def test_outputs_serialise_with_lon_lat_order() -> None:
    state = PipelineState(
        job_id="J5",
        detections=[make_detection(i) for i in range(4)],
        resources=[make_resource("MED", ResourceType.MEDICAL, 2)],
    )
    result = run_pipeline(state)
    collection = zones_geojson(result.zones)
    feature = collection["features"][0]
    lon, lat = (
        feature["geometry"]["coordinates"]
        if feature["geometry"]["type"] == "Point"
        else feature["geometry"]["coordinates"][0][0]
    )
    assert 80.0 < lon < 81.0 and 12.0 < lat < 14.0
    plan = plan_json(result)
    assert all("units" in a for a in plan["assignments"])
    json.dumps(collection)
    json.dumps(plan)
