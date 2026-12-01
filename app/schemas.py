"""Single source of truth for all Pydantic v2 request, response, and domain schemas."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class DamageLevel(StrEnum):
    """Categorical damage severity assigned to a detection or zone."""

    NONE = "none"
    MINOR = "minor"
    MODERATE = "moderate"
    SEVERE = "severe"
    CRITICAL = "critical"


class PriorityTier(StrEnum):
    """Triage urgency tier derived from incident zone priority score."""

    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class JobSourceType(StrEnum):
    """Supported imagery ingestion sources for an assessment job."""

    VIDEO = "video"
    IMAGES = "images"
    SYNTHETIC = "synthetic"


class JobState(StrEnum):
    """Lifecycle states of an asynchronous disaster-assessment job."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class ResourceType(StrEnum):
    """Emergency response unit categories."""

    MEDICAL = "medical"
    RESCUE = "rescue"
    ENGINEERING = "engineering"
    SHELTER = "shelter"
    UAV_RELAY = "uav_relay"
    SUPPLY = "supply"


class ResourceStatus(StrEnum):
    """Operational availability of a response resource."""

    AVAILABLE = "available"
    DISPATCHED = "dispatched"
    BUSY = "busy"
    OFFLINE = "offline"


class AssignmentStatus(StrEnum):
    """Lifecycle state of a resource dispatch assignment."""

    PROPOSED = "proposed"
    DISPATCHED = "dispatched"
    COMPLETED = "completed"


class Telemetry(BaseModel):
    """Per-frame UAV or satellite platform pose and location telemetry."""

    model_config = ConfigDict(extra="forbid")

    frame_index: int = Field(ge=0)
    timestamp_utc: datetime
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    altitude_m: float = Field(gt=0.0)
    heading_deg: float = Field(default=0.0, ge=0.0, lt=360.0)
    pitch_deg: float = Field(default=-90.0, ge=-180.0, le=180.0)
    roll_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    yaw_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    gsd_m_per_px: float | None = Field(default=None, gt=0.0)


class CameraIntrinsics(BaseModel):
    """Pinhole camera intrinsic calibration parameters in pixel units."""

    model_config = ConfigDict(extra="forbid")

    fx: float = Field(gt=0.0)
    fy: float = Field(gt=0.0)
    cx: float = Field(ge=0.0)
    cy: float = Field(ge=0.0)
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    fov_deg: float | None = Field(default=None, gt=0.0, lt=180.0)


class JobRequest(BaseModel):
    """Input payload to initiate a disaster assessment job."""

    model_config = ConfigDict(extra="forbid")

    source_type: JobSourceType
    source_uri: str | None = Field(default=None)
    telemetry: list[Telemetry] | None = Field(default=None)
    camera_intrinsics: CameraIntrinsics | None = Field(default=None)
    frame_stride: int | None = Field(default=None, ge=1, le=120)
    region_name: str | None = Field(default=None, max_length=120)
    use_synthetic_fallback: bool = Field(default=False)


class JobStatus(BaseModel):
    """Current progress and summary counts for an assessment job."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(min_length=1)
    status: JobState
    progress_pct: float = Field(ge=0.0, le=100.0)
    current_stage: str = Field(min_length=1)
    created_at_utc: datetime
    updated_at_utc: datetime
    error_message: str | None = Field(default=None)
    detection_count: int = Field(default=0, ge=0)
    zone_count: int = Field(default=0, ge=0)
    assignment_count: int = Field(default=0, ge=0)
    is_synthetic: bool = Field(default=False)


class Detection(BaseModel):
    """Geo-referenced object/damage detection produced from imagery."""

    model_config = ConfigDict(extra="forbid")

    detection_id: str | None = Field(default=None)
    object_class: str = Field(min_length=1)
    track_id: int | None = Field(default=None, ge=0)
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: tuple[float, float, float, float]
    frame_index: int = Field(ge=0)
    timestamp_utc: datetime
    lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    lon: float | None = Field(default=None, ge=-180.0, le=180.0)
    damage_level: DamageLevel
    is_synthetic: bool = Field(default=False)


class ExportResult(BaseModel):
    """Metadata describing exported video, CSV, and GeoJSON artifacts."""

    model_config = ConfigDict(extra="forbid")

    video_path: str = Field(min_length=1)
    csv_path: str = Field(min_length=1)
    geojson_path: str = Field(min_length=1)
    frames_written: int = Field(ge=0)
    detection_count: int = Field(ge=0)
    video_codec: str = Field(min_length=1)


class PriorityBreakdown(BaseModel):
    """Transparent heuristic breakdown explaining an incident zone priority score."""

    model_config = ConfigDict(extra="forbid")

    severity_score: float = Field(ge=0.0, le=1.0)
    density_score: float = Field(ge=0.0, le=1.0)
    vulnerability_score: float = Field(ge=0.0, le=1.0)
    accessibility_penalty: float = Field(ge=0.0, le=1.0)
    weighted_total: float = Field(ge=0.0, le=1.0)
    weights_used: dict[str, float]
    heuristic_note: str = Field(min_length=1)


class IncidentZone(BaseModel):
    """Spatially clustered disaster incident zone with priority triage breakdown."""

    model_config = ConfigDict(extra="forbid")

    zone_id: str = Field(min_length=1)
    centroid_lat: float = Field(ge=-90.0, le=90.0)
    centroid_lon: float = Field(ge=-180.0, le=180.0)
    radius_m: float = Field(ge=0.0)
    polygon_coords: list[tuple[float, float]] = Field(default_factory=list)
    detection_count: int = Field(ge=1)
    dominant_damage_level: DamageLevel
    affected_classes: dict[str, int] = Field(default_factory=dict)
    priority_score: float = Field(ge=0.0, le=1.0)
    priority_tier: PriorityTier
    priority_breakdown: PriorityBreakdown
    is_synthetic: bool = Field(default=False)


class Resource(BaseModel):
    """Emergency response asset available for dispatch."""

    model_config = ConfigDict(extra="forbid")

    resource_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    resource_type: ResourceType
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    capacity: int = Field(ge=1)
    available_units: int = Field(ge=0)
    speed_kmh: float = Field(gt=0.0)
    status: ResourceStatus = Field(default=ResourceStatus.AVAILABLE)
    is_synthetic: bool = Field(default=False)


class Assignment(BaseModel):
    """Resource-to-incident-zone dispatch plan with route, ETA, and rationale."""

    model_config = ConfigDict(extra="forbid")

    assignment_id: str = Field(min_length=1)
    zone_id: str = Field(min_length=1)
    resource_id: str = Field(min_length=1)
    route: list[tuple[float, float]] = Field(min_length=2)
    distance_km: float = Field(ge=0.0)
    eta_minutes: float = Field(ge=0.0)
    priority_score: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=1)
    units: int = Field(default=1, ge=1)
    status: AssignmentStatus = Field(default=AssignmentStatus.PROPOSED)
    is_heuristic: bool = Field(default=True)


class AgentTrace(BaseModel):
    """Audit log entry capturing an agent reasoning or planning step."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(min_length=1)
    job_id: str = Field(min_length=1)
    agent_name: str = Field(min_length=1)
    step_index: int = Field(ge=0)
    action: str = Field(min_length=1)
    input_summary: str
    output_summary: str
    rationale: str
    duration_ms: float = Field(ge=0.0)
    timestamp_utc: datetime
    is_heuristic: bool = Field(default=True)


class HealthResponse(BaseModel):
    """Service health-check payload returned by GET /api/health."""

    model_config = ConfigDict(extra="forbid")

    status: str = Field(default="ok")
    app_name: str
    version: str
    environment: str
    timestamp_utc: datetime


class JobDetailResponse(JobStatus):
    """Detailed job status with pipeline outputs, exports, and reasoning trace."""

    model_config = ConfigDict(extra="forbid")

    detections: list[Detection] = Field(default_factory=list)
    zones: list[IncidentZone] = Field(default_factory=list)
    assignments: list[Assignment] = Field(default_factory=list)
    traces: list[AgentTrace] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    blocked_roads: int = Field(default=0, ge=0)
    artifacts: dict[str, str] = Field(default_factory=dict)
