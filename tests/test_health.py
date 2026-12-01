"""Stage 1 smoke tests for app factory, health endpoint, static placeholder, and schemas."""

from datetime import UTC, datetime

from app.config import Settings
from app.main import create_app
from app.schemas import (
    AgentTrace,
    Assignment,
    CameraIntrinsics,
    DamageLevel,
    Detection,
    IncidentZone,
    JobRequest,
    JobSourceType,
    JobState,
    JobStatus,
    PriorityBreakdown,
    PriorityTier,
    Resource,
    ResourceType,
    Telemetry,
)
from fastapi.testclient import TestClient


def _test_client(tmp_path) -> TestClient:
    settings = Settings(data_dir=tmp_path / "data", environment="test")
    app = create_app(settings=settings)
    return TestClient(app)


def test_health_endpoint_returns_200(tmp_path) -> None:
    """GET /api/health returns HTTP 200 with service metadata."""
    with _test_client(tmp_path) as client:
        response = client.get("/api/health")
        if settings_has_onnx := client.app.state.settings.onnx_model_path.is_file():
            assert client.app.state.detector is not None
        else:
            assert client.app.state.detector is None
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["environment"] == "test"
    assert "timestamp_utc" in payload
    assert isinstance(settings_has_onnx, bool)


def test_root_serves_placeholder_html(tmp_path) -> None:
    """GET / serves the static placeholder index.html."""
    with _test_client(tmp_path) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "ISRO-Aegis" in response.text


def test_schemas_roundtrip_validation() -> None:
    """Core domain schemas validate and serialize cleanly."""
    now = datetime.now(tz=UTC)
    telemetry = Telemetry(
        frame_index=0,
        timestamp_utc=now,
        lat=13.0827,
        lon=80.2707,
        altitude_m=120.0,
    )
    intrinsics = CameraIntrinsics(
        fx=800.0,
        fy=800.0,
        cx=640.0,
        cy=360.0,
        image_width=1280,
        image_height=720,
    )
    job_req = JobRequest(
        source_type=JobSourceType.SYNTHETIC,
        telemetry=[telemetry],
        camera_intrinsics=intrinsics,
        use_synthetic_fallback=True,
    )
    job_status = JobStatus(
        job_id="job-001",
        status=JobState.PENDING,
        progress_pct=0.0,
        current_stage="queued",
        created_at_utc=now,
        updated_at_utc=now,
        is_synthetic=True,
    )
    detection = Detection(
        object_class="collapsed_building",
        track_id=1,
        confidence=0.88,
        bbox=(10.0, 20.0, 110.0, 140.0),
        frame_index=0,
        timestamp_utc=now,
        lat=13.0829,
        lon=80.2709,
        damage_level=DamageLevel.SEVERE,
        is_synthetic=True,
    )
    breakdown = PriorityBreakdown(
        severity_score=0.9,
        density_score=0.7,
        vulnerability_score=0.8,
        accessibility_penalty=0.3,
        weighted_total=0.74,
        weights_used={
            "severity": 0.4,
            "density": 0.25,
            "vulnerability": 0.2,
            "accessibility": 0.15,
        },
        heuristic_note="Heuristic weighted priority score",
    )
    zone = IncidentZone(
        zone_id="zone-01",
        centroid_lat=13.0829,
        centroid_lon=80.2709,
        radius_m=80.0,
        detection_count=3,
        dominant_damage_level=DamageLevel.SEVERE,
        affected_classes={"collapsed_building": 3},
        priority_score=0.74,
        priority_tier=PriorityTier.HIGH,
        priority_breakdown=breakdown,
        is_synthetic=True,
    )
    resource = Resource(
        resource_id="res-01",
        name="NDRF Unit Alpha",
        resource_type=ResourceType.RESCUE,
        lat=13.0900,
        lon=80.2800,
        capacity=10,
        available_units=10,
        speed_kmh=40.0,
    )
    assignment = Assignment(
        assignment_id="asg-01",
        zone_id=zone.zone_id,
        resource_id=resource.resource_id,
        route=[(13.0900, 80.2800), (13.0829, 80.2709)],
        distance_km=1.25,
        eta_minutes=2.0,
        priority_score=zone.priority_score,
        rationale="Closest rescue unit to high-priority collapsed building cluster",
    )
    trace = AgentTrace(
        trace_id="tr-01",
        job_id=job_status.job_id,
        agent_name="DispatcherAgent",
        step_index=0,
        action="assign_resource",
        input_summary="1 zone, 1 resource",
        output_summary="Assigned res-01 to zone-01",
        rationale="Minimized ETA for highest priority zone",
        duration_ms=4.2,
        timestamp_utc=now,
    )
    assert job_req.use_synthetic_fallback is True
    assert detection.track_id == 1
    assert assignment.zone_id == "zone-01"
    assert trace.agent_name == "DispatcherAgent"
