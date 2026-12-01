"""Pytest suite for Stage 2 detection, video generator caps, ByteTrack, and weights check."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from app.config import Settings
from app.core.detection import (
    _map_label_dict,
    detect_and_track_video,
    iter_video_frames,
    load_detector_at_startup,
)
from app.core.tracker import ByteTracker, RawDetection
from scripts.download_weights import compute_sha256, verify_checksum


def _write_dummy_mp4(path: Path, width: int, height: int, num_frames: int, fps: float) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), (i * 15) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_iter_video_frames_stride_duration_and_resolution_caps(tmp_path: Path) -> None:
    """Video generator yields every Nth frame and caps duration and 1080p resolution."""
    clip = tmp_path / "oversized.mp4"
    _write_dummy_mp4(clip, width=2560, height=1440, num_frames=40, fps=10.0)
    settings = Settings(
        data_dir=tmp_path / "data",
        frame_stride=5,
        max_video_duration_s=2,
        max_video_width=1920,
        max_video_height=1080,
    )
    frames = list(iter_video_frames(clip, settings))
    assert [f.frame_index for f in frames] == [0, 5, 10, 15]
    for vf in frames:
        h, w = vf.frame_bgr.shape[:2]
        assert w <= 1920
        assert h <= 1080


def test_bytetrack_assigns_stable_ids_and_recovers_low_conf() -> None:
    """ByteTracker maintains stable track IDs across motion and low-confidence frames."""
    tracker = ByteTracker(track_thresh=0.45, match_thresh=0.80, track_buffer=10)
    f0 = tracker.update(
        [RawDetection(bbox=(10.0, 10.0, 60.0, 80.0), confidence=0.85, object_class="person")]
    )
    f1 = tracker.update(
        [RawDetection(bbox=(14.0, 10.0, 64.0, 80.0), confidence=0.38, object_class="person")]
    )
    f2 = tracker.update(
        [RawDetection(bbox=(18.0, 10.0, 68.0, 80.0), confidence=0.82, object_class="person")]
    )
    assert len(f0) == 1
    assert len(f1) == 1
    assert len(f2) == 1
    assert f0[0].track_id == f1[0].track_id == f2[0].track_id


def test_bytetrack_separates_classes() -> None:
    """ByteTracker does not merge detections of different object classes."""
    tracker = ByteTracker(track_thresh=0.45, match_thresh=0.80, track_buffer=10)
    f0 = tracker.update(
        [RawDetection(bbox=(10.0, 10.0, 80.0, 80.0), confidence=0.90, object_class="person")]
    )
    f1 = tracker.update(
        [RawDetection(bbox=(10.0, 10.0, 80.0, 80.0), confidence=0.90, object_class="vehicle")]
    )
    assert f0[0].track_id != f1[0].track_id


def test_map_label_dict_includes_optional_building() -> None:
    """Class mapper supports person, vehicle subtypes, and optional building labels."""
    mapped = _map_label_dict(
        {0: "person", 2: "car", 5: "bus", 7: "truck", 8: "boat", 9: "building"}
    )
    assert mapped == {
        0: "person",
        2: "vehicle",
        5: "vehicle",
        7: "vehicle",
        8: "vehicle",
        9: "building",
    }


def test_verify_checksum_valid_and_mismatch(tmp_path: Path) -> None:
    """Checksum verifier accepts matching digest and deletes corrupted file."""
    target = tmp_path / "weights.onnx"
    target.write_bytes(b"onnx-test-bytes")
    digest = compute_sha256(target)
    verify_checksum(target, digest)
    assert target.is_file()

    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_checksum(target, "0" * 64)
    assert not target.exists()


class _FakeDetector:
    """Deterministic stub detector for testing detect_and_track_video."""

    def predict_frame(self, frame_bgr: np.ndarray) -> list[RawDetection]:
        h, w = frame_bgr.shape[:2]
        return [
            RawDetection(
                bbox=(10.0, 10.0, min(110.0, float(w)), min(120.0, float(h))),
                confidence=0.88,
                object_class="vehicle",
            )
        ]


def test_detect_and_track_video_produces_nullable_geo_detections(tmp_path: Path) -> None:
    """detect_and_track_video yields tracked Detection schemas with null lat/lon."""
    clip = tmp_path / "mini.mp4"
    _write_dummy_mp4(clip, width=320, height=240, num_frames=10, fps=10.0)
    settings = Settings(data_dir=tmp_path / "data", frame_stride=5)
    results = list(detect_and_track_video(clip, _FakeDetector(), settings))  # type: ignore[arg-type]
    assert len(results) == 2
    assert results[0][0].frame_index == 0
    assert results[1][0].frame_index == 5
    det0 = results[0][1][0]
    det1 = results[1][1][0]
    assert det0.track_id == det1.track_id == 1
    assert det0.lat is None
    assert det0.lon is None


def test_load_detector_at_startup_missing_weights_returns_none(tmp_path: Path) -> None:
    """Startup loader returns None cleanly when ONNX weights are absent."""
    settings = Settings(
        data_dir=tmp_path / "data",
        onnx_model_path=tmp_path / "missing.onnx",
    )
    assert load_detector_at_startup(settings) is None

