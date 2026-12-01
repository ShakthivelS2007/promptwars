"""Application configuration loaded exclusively from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Immutable application settings backed by environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        frozen=True,
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="ISRO-Aegis Disaster Assessment & Response")
    app_version: str = Field(default="0.1.0")
    environment: str = Field(default="development")
    log_level: str = Field(default="INFO")
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1, le=65535)

    # Paths
    data_dir: Path = Field(default=Path("data"))
    sqlite_db_path: Path = Field(default=Path("data/disaster_ops.db"))
    onnx_model_path: Path = Field(default=Path("data/models/yolov8n_disaster.onnx"))
    static_dir: Path = Field(default=Path("app/static"))

    # Resource & memory limits (Render free tier <512 MB RAM)
    max_upload_mb: int = Field(default=50, ge=1, le=500)
    max_video_frames: int = Field(default=300, ge=1, le=10000)
    max_image_dimension: int = Field(default=1280, ge=128, le=4096)
    request_timeout_s: int = Field(default=30, ge=1, le=600)
    max_concurrent_jobs: int = Field(default=1, ge=1, le=16)
    worker_memory_limit_mb: int = Field(default=450, ge=128, le=4096)

    # Video / Inference / ByteTrack
    frame_stride: int = Field(default=5, ge=1, le=120)
    detection_confidence_threshold: float = Field(default=0.35, ge=0.05, le=0.99)
    nms_iou_threshold: float = Field(default=0.45, ge=0.05, le=0.99)
    bytetrack_track_thresh: float = Field(default=0.45, ge=0.05, le=0.99)
    bytetrack_match_thresh: float = Field(default=0.80, ge=0.05, le=0.99)
    bytetrack_track_buffer: int = Field(default=30, ge=1, le=300)

    # Spatial clustering (DBSCAN)
    dbscan_eps_meters: float = Field(default=150.0, gt=0.0, le=10000.0)
    dbscan_min_samples: int = Field(default=2, ge=1, le=100)

    # Priority scoring weights (heuristic)
    priority_weight_severity: float = Field(default=0.40, ge=0.0, le=1.0)
    priority_weight_density: float = Field(default=0.25, ge=0.0, le=1.0)
    priority_weight_vulnerability: float = Field(default=0.20, ge=0.0, le=1.0)
    priority_weight_accessibility: float = Field(default=0.15, ge=0.0, le=1.0)

    # Priority tier thresholds
    critical_priority_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    high_priority_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    moderate_priority_threshold: float = Field(default=0.25, ge=0.0, le=1.0)

    # Routing & Dispatch
    default_speed_kmh: float = Field(default=35.0, gt=0.0, le=300.0)
    max_dispatch_radius_km: float = Field(default=100.0, gt=0.0, le=2000.0)

    # Secrets (env vars only)
    api_key: SecretStr | None = Field(default=None)
    llm_api_key: SecretStr | None = Field(default=None)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached immutable application settings loaded from the environment."""
    return Settings()
