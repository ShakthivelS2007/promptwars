"""FastAPI routes, SQLite-backed job store, and BackgroundTasks pipeline runner."""

import json
import logging
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import cv2
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status

from app.agents import orchestrator
from app.agents.base import ClaudeNarrator, Narrator, PipelineConfig, PipelineState, RuleNarrator
from app.config import Settings
from app.core import adapters, loaders, spatial
from app.core.detection import OnnxYoloDetector, detect_and_track_video, resolve_effective_fps
from app.core.export import export_all_artifacts
from app.schemas import (
    Assignment,
    CameraIntrinsics,
    Detection,
    JobDetailResponse,
    JobRequest,
    JobSourceType,
    JobState,
    JobStatus,
    Resource,
    Telemetry,
)
from app.security import DEFAULT_RATE_LIMIT, create_limiter

LOGGER = logging.getLogger(__name__)

# IP-keyed rate limiter shared with the FastAPI app's rate-limiting middleware.
_limiter = create_limiter()

router = APIRouter(prefix="/api", tags=["jobs"])

DEFAULT_HORIZONTAL_FOV_DEG = 70.0
DEFAULT_FRAME_WIDTH = 640
DEFAULT_FRAME_HEIGHT = 480
MIN_EXPORT_FPS = 1.0
PROGRESS_PENDING = 0.0
PROGRESS_DETECTION = 10.0
PROGRESS_AGENTS = 50.0
PROGRESS_COMPLETED = 100.0
DEMO_CLIP_REL_PATH = Path("samples/sample_clip.mp4")
DEMO_TELEMETRY_REL_PATH = Path("samples/telemetry.csv")
DEMO_RESOURCES_REL_PATH = Path("resources.json")
DEMO_FACILITIES_REL_PATH = Path("facilities.geojson")
DEMO_GRAPH_REL_PATH = Path("roads_demo.graphml")
OUTPUTS_SUBDIR = "outputs"
JSON_INDENT = 2
GENERIC_FAILURE_MESSAGE = "Job processing failed. Check server logs for details."


class JobStore:
    """Thread-safe SQLite store for disaster assessment job records."""

    def __init__(self, db_path: Path) -> None:
        """Initialize SQLite connection and ensure the jobs table exists."""
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    updated_at_utc TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )

    def save(self, job: JobDetailResponse) -> None:
        """Insert or update a serialized job record."""
        encoded = job.model_dump_json()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO jobs (job_id, updated_at_utc, payload_json)
                VALUES (?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    updated_at_utc = excluded.updated_at_utc,
                    payload_json = excluded.payload_json
                """,
                (job.job_id, job.updated_at_utc.isoformat(), encoded),
            )

    def get(self, job_id: str) -> JobDetailResponse | None:
        """Retrieve a job record by ID, or None if not found."""
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        if row is None:
            return None
        return JobDetailResponse.model_validate_json(row[0])

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()


@dataclass(frozen=True)
class _JobInputs:
    """Resolved file paths and overrides for a background job execution."""

    job_id: str
    video_path: Path
    stride: int
    telemetry: list[Telemetry] | None
    intrinsics: CameraIntrinsics | None
    is_synthetic: bool


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


def _get_detector(request: Request) -> OnnxYoloDetector | None:
    return getattr(request.app.state, "detector", None)


def _get_job_store(request: Request) -> JobStore:
    return request.app.state.job_store


def _get_road_network(request: Request) -> adapters.RoadNetwork | None:
    return getattr(request.app.state, "road_network", None)


def _require_detector(detector: OnnxYoloDetector | None) -> OnnxYoloDetector:
    """Return loaded detector or raise HTTP 503 if model weights are missing."""
    if detector is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Detection model weights are unavailable; run scripts.download_weights.",
        )
    return detector


def _resolve_video_path(payload: JobRequest, settings: Settings) -> Path:
    """Resolve and validate the input video file path from JobRequest."""
    if payload.source_uri:
        candidate = Path(payload.source_uri)
        if not candidate.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Requested video source_uri does not exist.",
            )
        return candidate
    if payload.source_type == JobSourceType.SYNTHETIC:
        demo_clip = settings.data_dir / DEMO_CLIP_REL_PATH
        if not demo_clip.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Synthetic sample clip is unavailable.",
            )
        return demo_clip
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="source_uri is required when source_type is not synthetic.",
    )


def _new_pending_job(job_id: str, is_synthetic: bool) -> JobDetailResponse:
    """Construct an initial pending JobDetailResponse."""
    now = datetime.now(tz=UTC)
    return JobDetailResponse(
        job_id=job_id,
        status=JobState.PENDING,
        progress_pct=PROGRESS_PENDING,
        current_stage="queued",
        created_at_utc=now,
        updated_at_utc=now,
        is_synthetic=is_synthetic,
    )


def _to_job_status(detail: JobDetailResponse) -> JobStatus:
    """Project JobDetailResponse down to the lightweight JobStatus summary."""
    return JobStatus(
        job_id=detail.job_id,
        status=detail.status,
        progress_pct=detail.progress_pct,
        current_stage=detail.current_stage,
        created_at_utc=detail.created_at_utc,
        updated_at_utc=detail.updated_at_utc,
        error_message=detail.error_message,
        detection_count=detail.detection_count,
        zone_count=detail.zone_count,
        assignment_count=detail.assignment_count,
        is_synthetic=detail.is_synthetic,
    )


def _update_progress(
    store: JobStore,
    job: JobDetailResponse,
    stage: str,
    progress_pct: float,
) -> JobDetailResponse:
    """Persist an intermediate processing stage update."""
    updated = job.model_copy(
        update={
            "status": JobState.PROCESSING,
            "current_stage": stage,
            "progress_pct": progress_pct,
            "updated_at_utc": datetime.now(tz=UTC),
        }
    )
    store.save(updated)
    return updated


def _probe_video_dimensions(video_path: Path) -> tuple[int, int]:
    """Read (width, height) from video metadata with safe fallback dimensions."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w > 0 and h > 0:
            return w, h
        return DEFAULT_FRAME_WIDTH, DEFAULT_FRAME_HEIGHT
    finally:
        cap.release()


def _load_optional_telemetry(
    override: list[Telemetry] | None,
    settings: Settings,
    allow_demo_fallback: bool,
) -> list[Telemetry]:
    """Use supplied telemetry or load sample telemetry.csv when appropriate."""
    if override is not None:
        return override
    telem_path = settings.data_dir / DEMO_TELEMETRY_REL_PATH
    if allow_demo_fallback and telem_path.is_file():
        return loaders.load_telemetry_csv(telem_path)
    return []


def _load_optional_resources(settings: Settings) -> list[Resource]:
    """Load resources.json from data_dir if present."""
    path = settings.data_dir / DEMO_RESOURCES_REL_PATH
    return loaders.load_resources(path) if path.is_file() else []


def _load_optional_facilities(settings: Settings) -> list[spatial.Facility]:
    """Load facilities.geojson from data_dir if present."""
    path = settings.data_dir / DEMO_FACILITIES_REL_PATH
    return loaders.load_facilities(path) if path.is_file() else []


def _resolve_road_network(
    cached: adapters.RoadNetwork | None,
    settings: Settings,
) -> adapters.RoadNetwork | None:
    """Return cached RoadNetwork or load roads_demo.graphml once if present."""
    if cached is not None:
        return cached
    graph_path = settings.data_dir / DEMO_GRAPH_REL_PATH
    if not graph_path.is_file():
        return None
    return adapters.RoadNetwork.from_graph(spatial.load_road_graph(graph_path))


def _build_pipeline_config(settings: Settings) -> PipelineConfig:
    """Construct PipelineConfig from immutable environment settings."""
    return PipelineConfig(
        route_speed_kmh=settings.default_speed_kmh,
        tier_thresholds=(
            settings.moderate_priority_threshold,
            settings.high_priority_threshold,
            settings.critical_priority_threshold,
        ),
    )


def _choose_narrator(settings: Settings) -> Narrator:
    """Use ClaudeNarrator when LLM_API_KEY is configured, else RuleNarrator."""
    if settings.llm_api_key is not None:
        secret = settings.llm_api_key.get_secret_value().strip()
        if secret:
            return ClaudeNarrator(api_key=secret)
    return RuleNarrator()


def _build_pipeline_state(
    inputs: _JobInputs,
    detections: list[Detection],
    settings: Settings,
    cached_network: adapters.RoadNetwork | None,
) -> PipelineState:
    """Assemble per-job PipelineState from detections, loaders, and road graph."""
    width, height = _probe_video_dimensions(inputs.video_path)
    intrinsics = inputs.intrinsics or loaders.intrinsics_from_fov(
        width, height, DEFAULT_HORIZONTAL_FOV_DEG
    )
    return PipelineState(
        job_id=inputs.job_id,
        detections=detections,
        resources=_load_optional_resources(settings),
        facilities=_load_optional_facilities(settings),
        telemetry=_load_optional_telemetry(inputs.telemetry, settings, inputs.is_synthetic),
        intrinsics=intrinsics,
        network=_resolve_road_network(cached_network, settings),
        config=_build_pipeline_config(settings),
    )


def _write_agent_exports(
    output_dir: Path,
    result: orchestrator.PipelineResult,
) -> tuple[Path, Path]:
    """Write zones.geojson and plan.json alongside detection exports."""
    zones_path = output_dir / "zones.geojson"
    plan_path = output_dir / "plan.json"
    zones_path.write_text(
        json.dumps(orchestrator.zones_geojson(result.zones), indent=JSON_INDENT),
        encoding="utf-8",
    )
    plan_path.write_text(
        json.dumps(orchestrator.plan_json(result), indent=JSON_INDENT),
        encoding="utf-8",
    )
    return zones_path, plan_path


def _enrich_assignments(result: orchestrator.PipelineResult) -> list[Assignment]:
    """Attach planned unit counts onto Assignment schema instances."""
    return [
        item.model_copy(update={"units": result.units.get(item.assignment_id, item.units)})
        for item in result.assignments
    ]


def _execute_job_task(
    inputs: _JobInputs,
    detector: OnnxYoloDetector,
    settings: Settings,
    store: JobStore,
    cached_network: adapters.RoadNetwork | None,
) -> None:
    """Run detection, export, agent pipeline, and persist final or error state."""
    current = store.get(inputs.job_id) or _new_pending_job(inputs.job_id, inputs.is_synthetic)
    try:
        current = _update_progress(store, current, "detection", PROGRESS_DETECTION)
        output_dir = settings.data_dir / OUTPUTS_SUBDIR / inputs.job_id
        raw_fps = resolve_effective_fps(inputs.video_path, settings)
        fps = max(MIN_EXPORT_FPS, raw_fps / inputs.stride)
        stream = detect_and_track_video(inputs.video_path, detector, settings, stride=inputs.stride)
        detections, export_result = export_all_artifacts(stream, output_dir, fps=fps)
        current = _update_progress(store, current, "agent_pipeline", PROGRESS_AGENTS)
        state = _build_pipeline_state(inputs, detections, settings, cached_network)
        result = orchestrator.run_pipeline(state, narrator=_choose_narrator(settings))
        zones_path, plan_path = _write_agent_exports(output_dir, result)
        _save_completed_job(store, current, result, export_result, zones_path, plan_path)
    except orchestrator.AgentFailure as exc:
        LOGGER.exception("Agent pipeline failed for job %s", inputs.job_id)
        _save_failed_job(store, current, str(exc))
    except Exception:
        LOGGER.exception("Unexpected error processing job %s", inputs.job_id)
        _save_failed_job(store, current, GENERIC_FAILURE_MESSAGE)


def _save_completed_job(
    store: JobStore,
    current: JobDetailResponse,
    result: orchestrator.PipelineResult,
    export_result: object,
    zones_path: Path,
    plan_path: Path,
) -> None:
    """Persist completed job outputs, artifacts, and reasoning traces."""
    completed = current.model_copy(
        update={
            "status": JobState.COMPLETED,
            "progress_pct": PROGRESS_COMPLETED,
            "current_stage": "completed",
            "updated_at_utc": datetime.now(tz=UTC),
            "detection_count": len(result.detections),
            "zone_count": len(result.zones),
            "assignment_count": len(result.assignments),
            "detections": list(result.detections),
            "zones": list(result.zones),
            "assignments": _enrich_assignments(result),
            "traces": list(result.traces),
            "notes": list(result.notes),
            "blocked_roads": result.blocked_roads,
            "artifacts": {
                "annotated_mp4": getattr(export_result, "video_path", ""),
                "detections_csv": getattr(export_result, "csv_path", ""),
                "detections_geojson": getattr(export_result, "geojson_path", ""),
                "zones_geojson": str(zones_path),
                "plan_json": str(plan_path),
            },
        }
    )
    store.save(completed)


def _save_failed_job(
    store: JobStore,
    current: JobDetailResponse,
    sanitised_message: str,
) -> None:
    """Persist a failed job with a client-safe error message (never a traceback)."""
    failed = current.model_copy(
        update={
            "status": JobState.FAILED,
            "current_stage": "failed",
            "updated_at_utc": datetime.now(tz=UTC),
            "error_message": sanitised_message,
        }
    )
    store.save(failed)


@router.post(
    "/jobs",
    response_model=JobStatus,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["jobs"],
    summary="Queue a disaster assessment job",
    description="Accept a server-side source_uri JobRequest and queue an asynchronous "
    "disaster assessment job via BackgroundTasks.",
)
@_limiter.limit(DEFAULT_RATE_LIMIT)
def create_job(
    request: Request,
    payload: JobRequest,
    background_tasks: BackgroundTasks,
    settings: Settings = Depends(_get_settings),
    detector: OnnxYoloDetector | None = Depends(_get_detector),
    store: JobStore = Depends(_get_job_store),
    road_network: adapters.RoadNetwork | None = Depends(_get_road_network),
) -> JobStatus:
    """Queue an asynchronous disaster assessment job via BackgroundTasks."""
    active_detector = _require_detector(detector)
    video_path = _resolve_video_path(payload, settings)
    job_id = f"job-{uuid4().hex[:12]}"
    is_synthetic = (
        payload.source_type == JobSourceType.SYNTHETIC or payload.use_synthetic_fallback
    )
    pending = _new_pending_job(job_id, is_synthetic=is_synthetic)
    store.save(pending)
    inputs = _JobInputs(
        job_id=job_id,
        video_path=video_path,
        stride=payload.frame_stride or settings.frame_stride,
        telemetry=payload.telemetry,
        intrinsics=payload.camera_intrinsics,
        is_synthetic=is_synthetic,
    )
    background_tasks.add_task(
        _execute_job_task, inputs, active_detector, settings, store, road_network
    )
    return _to_job_status(pending)


@router.post(
    "/demo",
    response_model=JobStatus,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["jobs"],
    summary="Run the bundled demo disaster assessment job",
    description="Queue a disaster assessment job over the bundled Velachery demo dataset.",
)
@_limiter.limit(DEFAULT_RATE_LIMIT)
def run_demo_job(
    request: Request,
    background_tasks: BackgroundTasks,
    settings: Settings = Depends(_get_settings),
    detector: OnnxYoloDetector | None = Depends(_get_detector),
    store: JobStore = Depends(_get_job_store),
    road_network: adapters.RoadNetwork | None = Depends(_get_road_network),
) -> JobStatus:
    """Queue a disaster assessment job over the bundled Velachery demo dataset."""
    active_detector = _require_detector(detector)
    demo_clip = settings.data_dir / DEMO_CLIP_REL_PATH
    if not demo_clip.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Demo video clip not found in data/samples.",
        )
    job_id = f"demo-{uuid4().hex[:12]}"
    pending = _new_pending_job(job_id, is_synthetic=True)
    store.save(pending)
    inputs = _JobInputs(
        job_id=job_id,
        video_path=demo_clip,
        stride=settings.frame_stride,
        telemetry=None,
        intrinsics=None,
        is_synthetic=True,
    )
    background_tasks.add_task(
        _execute_job_task, inputs, active_detector, settings, store, road_network
    )
    return _to_job_status(pending)


@router.get(
    "/jobs/{job_id}",
    response_model=JobDetailResponse,
    tags=["jobs"],
    summary="Get job status and results",
    description="Fetch job status, detections, zones, assignments, artifacts, and agent traces.",
)
def get_job(
    job_id: str,
    store: JobStore = Depends(_get_job_store),
) -> JobDetailResponse:
    """Fetch job status, detections, zones, assignments, artifacts, and agent traces."""
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    return job
