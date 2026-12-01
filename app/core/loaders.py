"""Loaders for demo data: telemetry CSV, resources JSON, facilities GeoJSON.

All loaders validate through the schemas and raise ``ValueError`` with a clear
message on bad input. Files above ``MAX_FILE_BYTES`` are rejected.
"""

import csv
import json
import math
from pathlib import Path

from app.core.spatial import Facility
from app.schemas import CameraIntrinsics, Resource, Telemetry

MAX_FILE_BYTES = 5_000_000
MAX_TELEMETRY_ROWS = 20_000
TELEMETRY_FIELDS = (
    "frame_index",
    "timestamp_utc",
    "lat",
    "lon",
    "altitude_m",
    "heading_deg",
    "pitch_deg",
    "roll_deg",
    "yaw_deg",
    "gsd_m_per_px",
)
FACILITY_KINDS = frozenset({"hospital", "shelter", "school", "fire_station"})


def _read_text(path: Path) -> str:
    """Read a small text file, refusing oversized ones."""
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"{path.name} is larger than {MAX_FILE_BYTES} bytes")
    return path.read_text(encoding="utf-8")


def load_telemetry_csv(path: Path) -> list[Telemetry]:
    """Parse a telemetry CSV; empty cells fall back to schema defaults."""
    rows = list(csv.DictReader(_read_text(path).splitlines()))
    if len(rows) > MAX_TELEMETRY_ROWS:
        raise ValueError("telemetry has too many rows")
    parsed: list[Telemetry] = []
    for number, row in enumerate(rows, start=2):
        clean = {
            key: row[key].strip()
            for key in TELEMETRY_FIELDS
            if row.get(key) is not None and row[key].strip() != ""
        }
        try:
            parsed.append(Telemetry.model_validate(clean))
        except ValueError as exc:
            raise ValueError(f"{path.name} line {number}: {exc}") from exc
    return parsed


def load_resources(path: Path) -> list[Resource]:
    """Parse resources.json; ``is_synthetic`` is dropped if the schema lacks it."""
    data = json.loads(_read_text(path))
    if not isinstance(data, list):
        raise ValueError("resources file must hold a JSON list")
    has_flag = "is_synthetic" in Resource.model_fields
    resources: list[Resource] = []
    for item in data:
        record = dict(item)
        if not has_flag:
            record.pop("is_synthetic", None)
        resources.append(Resource.model_validate(record))
    return resources


def load_facilities(path: Path) -> list[Facility]:
    """Parse a GeoJSON FeatureCollection of Point facilities (lon, lat order)."""
    data = json.loads(_read_text(path))
    facilities: list[Facility] = []
    for index, feature in enumerate(data.get("features", [])):
        geometry = feature.get("geometry") or {}
        props = feature.get("properties") or {}
        kind = str(props.get("kind", ""))
        if geometry.get("type") != "Point" or kind not in FACILITY_KINDS:
            continue
        lon, lat = geometry["coordinates"][:2]
        facilities.append(
            Facility(
                facility_id=f"F{index}",
                name=str(props.get("name") or "unnamed"),
                kind=kind,
                lat=float(lat),
                lon=float(lon),
            )
        )
    return facilities


def intrinsics_from_fov(
    width_px: int, height_px: int, horizontal_fov_deg: float
) -> CameraIntrinsics:
    """Estimate pinhole intrinsics from the horizontal field of view."""
    focal_px = (width_px / 2.0) / math.tan(math.radians(horizontal_fov_deg) / 2.0)
    return CameraIntrinsics(
        fx=focal_px,
        fy=focal_px,
        cx=width_px / 2.0,
        cy=height_px / 2.0,
        image_width=width_px,
        image_height=height_px,
        fov_deg=horizontal_fov_deg,
    )
