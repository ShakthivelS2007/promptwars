"""Pytest suite for Stage 2 CSV, GeoJSON, and H.264 MP4 exporters."""

import csv
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pytest
from app.core.detection import VideoFrame
from app.core.export import (
    draw_detections_on_frame,
    export_all_artifacts,
    export_detections_csv,
    export_detections_geojson,
)
from app.schemas import DamageLevel, Detection


def _sample_detections() -> list[Detection]:
    now = datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC)
    return [
        Detection(
            detection_id="det-1",
            object_class="person",
            track_id=1,
            confidence=0.91,
            bbox=(20.0, 30.0, 90.0, 160.0),
            frame_index=0,
            timestamp_utc=now,
            lat=None,
            lon=None,
            damage_level=DamageLevel.NONE,
        ),
        Detection(
            detection_id="det-2",
            object_class="vehicle",
            track_id=2,
            confidence=0.84,
            bbox=(120.0, 80.0, 260.0, 190.0),
            frame_index=5,
            timestamp_utc=now,
            lat=13.0827,
            lon=80.2707,
            damage_level=DamageLevel.MODERATE,
        ),
    ]


def test_export_detections_csv(tmp_path: Path) -> None:
    """CSV exporter writes header and rows with nullable lat/lon."""
    detections = _sample_detections()
    csv_path = export_detections_csv(detections, tmp_path / "detections.csv")
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["object_class"] == "person"
    assert rows[0]["track_id"] == "1"
    assert rows[0]["lat"] == ""
    assert rows[0]["lon"] == ""
    assert rows[1]["object_class"] == "vehicle"
    assert float(rows[1]["lat"]) == 13.0827
    assert float(rows[1]["lon"]) == 80.2707


def test_export_detections_geojson(tmp_path: Path) -> None:
    """GeoJSON exporter produces valid FeatureCollection with nullable Point geometry."""
    detections = _sample_detections()
    geojson_path = export_detections_geojson(detections, tmp_path / "detections.geojson")
    assert geojson_path.is_file()
    payload = json.loads(geojson_path.read_text(encoding="utf-8"))
    assert payload["type"] == "FeatureCollection"
    features = payload["features"]
    assert len(features) == 2
    assert features[0]["geometry"] is None
    assert features[0]["properties"]["track_id"] == 1
    assert features[1]["geometry"] == {"type": "Point", "coordinates": [80.2707, 13.0827]}


def test_draw_detections_modifies_copy_not_input() -> None:
    """Drawing annotations leaves source frame unchanged and alters copy."""
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    dets = [_sample_detections()[0]]
    annotated = draw_detections_on_frame(frame, dets)
    assert frame.sum() == 0
    assert annotated.sum() > 0


def test_export_all_artifacts_h264_mp4(tmp_path: Path) -> None:
    """Full artifact export produces readable H.264 MP4, CSV, and GeoJSON."""
    dets = _sample_detections()
    frames = [
        (
            VideoFrame(
                frame_index=0,
                timestamp_sec=0.0,
                frame_bgr=np.full((240, 320, 3), 40, dtype=np.uint8),
            ),
            [dets[0]],
        ),
        (
            VideoFrame(
                frame_index=5,
                timestamp_sec=0.5,
                frame_bgr=np.full((240, 320, 3), 80, dtype=np.uint8),
            ),
            [dets[1]],
        ),
    ]
    exported_dets, result = export_all_artifacts(frames, tmp_path / "out", fps=4.0)
    assert len(exported_dets) == 2
    assert result.frames_written == 2
    assert result.detection_count == 2
    video_file = Path(result.video_path)
    assert video_file.is_file() and video_file.stat().st_size > 0
    assert Path(result.csv_path).is_file()
    assert Path(result.geojson_path).is_file()

    cap = cv2.VideoCapture(str(video_file))
    try:
        read_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert read_frames == 2
    finally:
        cap.release()

    if shutil.which("ffprobe") and result.video_codec == "libx264":
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,pix_fmt",
                "-of",
                "json",
                str(video_file),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if probe.returncode != 0:
            pytest.skip("ffprobe unusable in this environment")
        stream_info = json.loads(probe.stdout)["streams"][0]
        assert stream_info["codec_name"] == "h264"
        assert stream_info["pix_fmt"] == "yuv420p"


def test_export_empty_detections(tmp_path: Path) -> None:
    """CSV and GeoJSON exporters handle zero detections cleanly."""
    csv_path = export_detections_csv([], tmp_path / "empty.csv")
    geojson_path = export_detections_geojson([], tmp_path / "empty.geojson")
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(geojson_path.read_text(encoding="utf-8")) == {
        "type": "FeatureCollection",
        "features": [],
    }
