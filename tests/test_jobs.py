"""Tests for /api/jobs, /api/demo, BackgroundTasks pipeline, and error sanitization."""

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from app.agents import orchestrator
from app.config import Settings
from app.core.tracker import RawDetection
from app.main import create_app
from app.schemas import Assignment, JobRequest, JobSourceType, Resource, ResourceType
from fastapi.testclient import TestClient


class _StubDetector:
    """Fast deterministic detector stub for API pipeline tests."""

    def predict_frame(self, frame_bgr: np.ndarray) -> list[RawDetection]:
        h, w = frame_bgr.shape[:2]
        return [
            RawDetection(
                bbox=(20.0, 20.0, min(140.0, float(w)), min(140.0, float(h))),
                confidence=0.91,
                object_class="person",
            ),
            RawDetection(
                bbox=(160.0, 40.0, min(300.0, float(w)), min(180.0, float(h))),
                confidence=0.87,
                object_class="vehicle",
            ),
        ]


def _write_test_clip(path: Path, frames: int = 10, fps: float = 10.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    try:
        for i in range(frames):
            frame = np.full((240, 320, 3), (i * 20) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def _seed_demo_dir(data_dir: Path) -> Path:
    samples = data_dir / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    clip = samples / "sample_clip.mp4"
    _write_test_clip(clip)
    shutil.copyfile(Path("data/samples/telemetry.csv"), samples / "telemetry.csv")
    shutil.copyfile(Path("data/resources.json"), data_dir / "resources.json")
    shutil.copyfile(Path("data/facilities.geojson"), data_dir / "facilities.geojson")
    shutil.copyfile(Path("data/roads_demo.graphml"), data_dir / "roads_demo.graphml")
    return clip


def _make_settings(tmp_path: Path, data_dir: Path | None = None) -> Settings:
    target_data = data_dir or (tmp_path / "data")
    return Settings(
        data_dir=target_data,
        sqlite_db_path=tmp_path / "jobs.db",
        onnx_model_path=tmp_path / "missing.onnx",
        environment="test",
    )


def test_schema_resource_is_synthetic_and_assignment_units() -> None:
    """Resource accepts is_synthetic and Assignment validates units >= 1."""
    res = Resource(
        resource_id="R1",
        name="Unit 1",
        resource_type=ResourceType.RESCUE,
        lat=12.97,
        lon=80.21,
        capacity=5,
        available_units=5,
        speed_kmh=40.0,
        is_synthetic=True,
    )
    asg = Assignment(
        assignment_id="A1",
        zone_id="Z0",
        resource_id="R1",
        route=[(12.97, 80.21), (12.98, 80.22)],
        distance_km=1.4,
        eta_minutes=2.1,
        priority_score=0.7,
        rationale="Nearest rescue unit",
        units=2,
    )
    assert res.is_synthetic is True
    assert asg.units == 2


def test_demo_and_jobs_return_503_when_weights_missing(tmp_path: Path) -> None:
    """Missing ONNX weights yield a clear 503 response instead of crashing."""
    settings = _make_settings(tmp_path)
    with TestClient(create_app(settings=settings)) as client:
        demo_resp = client.post("/api/demo")
        job_resp = client.post(
            "/api/jobs",
            json=JobRequest(source_type=JobSourceType.SYNTHETIC).model_dump(mode="json"),
        )
    assert demo_resp.status_code == 503
    assert job_resp.status_code == 503
    assert "weights" in demo_resp.json()["detail"].lower()


def test_get_unknown_job_returns_404(tmp_path: Path) -> None:
    """GET /api/jobs/{id} returns 404 for unknown job IDs."""
    with TestClient(create_app(settings=_make_settings(tmp_path))) as client:
        resp = client.get("/api/jobs/nonexistent")
    assert resp.status_code == 404


def test_post_demo_runs_pipeline_and_writes_all_exports(tmp_path: Path) -> None:
    """POST /api/demo runs detection, exports, and 5-agent pipeline with traces."""
    data_dir = tmp_path / "data"
    _seed_demo_dir(data_dir)
    settings = _make_settings(tmp_path, data_dir=data_dir)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        app.state.detector = _StubDetector()
        post_resp = client.post("/api/demo")
        assert post_resp.status_code == 202
        job_id = post_resp.json()["job_id"]
        detail_resp = client.get(f"/api/jobs/{job_id}")

    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["status"] == "completed"
    assert detail["detection_count"] > 0
    assert detail["zone_count"] >= 1
    assert len(detail["traces"]) == 5
    assert [t["agent_name"] for t in detail["traces"]] == [
        "ImageInterpretationAgent",
        "DamageAnalysisAgent",
        "SpatialReasoningAgent",
        "PrioritisationAgent",
        "ResponsePlannerAgent",
    ]
    artifacts = detail["artifacts"]
    for key in (
        "annotated_mp4",
        "detections_csv",
        "detections_geojson",
        "zones_geojson",
        "plan_json",
    ):
        assert Path(artifacts[key]).is_file(), f"Missing artifact {key}"

    zones_fc = json.loads(Path(artifacts["zones_geojson"]).read_text(encoding="utf-8"))
    plan_data = json.loads(Path(artifacts["plan_json"]).read_text(encoding="utf-8"))
    assert zones_fc["type"] == "FeatureCollection"
    assert len(zones_fc["features"]) == detail["zone_count"]
    assert "assignments" in plan_data and "unmet" in plan_data


def test_post_jobs_with_explicit_clip_and_telemetry(tmp_path: Path) -> None:
    """POST /api/jobs executes BackgroundTasks pipeline for explicit video URI."""
    data_dir = tmp_path / "data"
    clip = _seed_demo_dir(data_dir)
    settings = _make_settings(tmp_path, data_dir=data_dir)
    app = create_app(settings=settings)
    now = datetime(2026, 12, 1, 5, 30, 0, tzinfo=UTC)
    later = datetime(2026, 12, 1, 5, 30, 5, tzinfo=UTC)
    req = JobRequest(
        source_type=JobSourceType.VIDEO,
        source_uri=str(clip),
        telemetry=[
            {
                "frame_index": 0,
                "timestamp_utc": now.isoformat(),
                "lat": 12.9784,
                "lon": 80.2185,
                "altitude_m": 120.0,
                "heading_deg": 0.0,
                "pitch_deg": -90.0,
            },
            {
                "frame_index": 50,
                "timestamp_utc": later.isoformat(),
                "lat": 12.9786,
                "lon": 80.2187,
                "altitude_m": 120.0,
                "heading_deg": 0.0,
                "pitch_deg": -90.0,
            },
        ],
    )
    with TestClient(app) as client:
        app.state.detector = _StubDetector()
        post_resp = client.post("/api/jobs", json=req.model_dump(mode="json"))
        assert post_resp.status_code == 202
        detail_resp = client.get(f"/api/jobs/{post_resp.json()['job_id']}")

    detail = detail_resp.json()
    assert detail["status"] == "completed"
    assert detail["assignment_count"] >= 1
    assert all(a["units"] >= 1 for a in detail["assignments"])


def test_agent_failure_produces_sanitised_error_no_traceback(
    tmp_path: Path, monkeypatch
) -> None:
    """AgentFailure and unexpected errors never expose stack traces on job status."""
    data_dir = tmp_path / "data"
    _seed_demo_dir(data_dir)
    settings = _make_settings(tmp_path, data_dir=data_dir)
    app = create_app(settings=settings)

    def _raise_agent_failure(*args, **kwargs):
        raise orchestrator.AgentFailure("SpatialReasoningAgent failed")

    monkeypatch.setattr(orchestrator, "run_pipeline", _raise_agent_failure)
    with TestClient(app) as client:
        app.state.detector = _StubDetector()
        resp = client.post("/api/demo")
        detail = client.get(f"/api/jobs/{resp.json()['job_id']}").json()
    assert detail["status"] == "failed"
    assert detail["error_message"] == "SpatialReasoningAgent failed"
    assert "Traceback" not in detail["error_message"]

    def _raise_unexpected(*args, **kwargs):
        raise RuntimeError("secret /var/private/token boom")

    monkeypatch.setattr(orchestrator, "run_pipeline", _raise_unexpected)
    with TestClient(app) as client:
        app.state.detector = _StubDetector()
        resp2 = client.post("/api/demo")
        detail2 = client.get(f"/api/jobs/{resp2.json()['job_id']}").json()
    assert detail2["status"] == "failed"
    assert "secret" not in detail2["error_message"]
    assert "Traceback" not in detail2["error_message"]
