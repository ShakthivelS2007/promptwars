"""Artifact exporters for annotated H.264 MP4 video, CSV, and GeoJSON."""

import csv
import json
import logging
import shutil
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np

from app.core.detection import VideoFrame
from app.schemas import Detection, ExportResult

LOGGER = logging.getLogger(__name__)

CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "person": (60, 220, 60),
    "vehicle": (245, 165, 35),
    "building": (65, 90, 240),
}
DEFAULT_COLOR_BGR = (220, 220, 60)
DRAW_FONT_SCALE = 0.55
DRAW_THICKNESS = 2
DRAW_TEXT_MIN_Y = 18
DRAW_TEXT_OFFSET_Y = 6
CSV_FIELDNAMES = [
    "detection_id",
    "object_class",
    "track_id",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "frame_index",
    "timestamp_utc",
    "lat",
    "lon",
    "damage_level",
    "is_synthetic",
]


def draw_detections_on_frame(
    frame_bgr: np.ndarray,
    detections: Sequence[Detection],
) -> np.ndarray:
    """Return a copy of frame_bgr annotated with bounding boxes, class, and track ID."""
    annotated = frame_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox)
        color = CLASS_COLORS_BGR.get(det.object_class, DEFAULT_COLOR_BGR)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, DRAW_THICKNESS)
        track_label = f"#{det.track_id}" if det.track_id is not None else "#-"
        caption = f"{det.object_class} {track_label} {det.confidence:.2f}"
        text_y = max(DRAW_TEXT_MIN_Y, y1 - DRAW_TEXT_OFFSET_Y)
        cv2.putText(
            annotated,
            caption,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            DRAW_FONT_SCALE,
            color,
            DRAW_THICKNESS,
            cv2.LINE_AA,
        )
    return annotated


class H264VideoWriter:
    """Streaming MP4 writer piping raw BGR frames to ffmpeg libx264 for browser playback."""

    def __init__(self, output_path: Path, width: int, height: int, fps: float) -> None:
        """Initialize ffmpeg libx264 writer or OpenCV mp4v fallback if ffmpeg is absent."""
        self._output_path = output_path
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        self._width = width
        self._height = height
        self._fps = fps
        self._proc: subprocess.Popen[bytes] | None = None
        self._cv_writer: cv2.VideoWriter | None = None
        self.codec = "libx264"
        self._open_sink()

    def _open_sink(self) -> None:
        """Open ffmpeg stdin subprocess or OpenCV fallback writer."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            cmd = _build_ffmpeg_command(
                ffmpeg_bin, self._output_path, self._width, self._height, self._fps
            )
            self._proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
            )
            return
        LOGGER.warning("ffmpeg not found on PATH; falling back to OpenCV mp4v codec")
        self.codec = "mp4v_fallback"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._cv_writer = cv2.VideoWriter(
            str(self._output_path), fourcc, self._fps, (self._width, self._height)
        )

    def write(self, frame_bgr: np.ndarray) -> None:
        """Write one BGR frame matching the configured dimensions."""
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(frame_bgr.tobytes())
            return
        if self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)

    def close(self) -> None:
        """Flush and finalize the output MP4 container."""
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            _, stderr_bytes = self._proc.communicate()
            if self._proc.returncode != 0:
                err_msg = stderr_bytes.decode("utf-8", errors="replace")
                raise RuntimeError(f"ffmpeg encoding failed: {err_msg}")
            self._proc = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None

    def __enter__(self) -> "H264VideoWriter":
        """Enter context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Finalize writer on context exit."""
        self.close()


def _build_ffmpeg_command(
    ffmpeg_bin: str,
    output_path: Path,
    width: int,
    height: int,
    fps: float,
) -> list[str]:
    """Construct ffmpeg command producing browser-compatible yuv420p H.264 MP4."""
    return [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "-",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]


def export_detections_csv(detections: Sequence[Detection], output_path: Path) -> Path:
    """Write detections to a UTF-8 CSV file with nullable lat/lon columns."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for det in detections:
            writer.writerow(_detection_to_csv_row(det))
    return output_path


def _detection_to_csv_row(det: Detection) -> dict[str, object]:
    """Serialize a Detection model into a flat CSV row mapping."""
    return {
        "detection_id": det.detection_id or "",
        "object_class": det.object_class,
        "track_id": det.track_id if det.track_id is not None else "",
        "confidence": det.confidence,
        "x1": det.bbox[0],
        "y1": det.bbox[1],
        "x2": det.bbox[2],
        "y2": det.bbox[3],
        "frame_index": det.frame_index,
        "timestamp_utc": det.timestamp_utc.isoformat(),
        "lat": det.lat if det.lat is not None else "",
        "lon": det.lon if det.lon is not None else "",
        "damage_level": det.damage_level.value,
        "is_synthetic": det.is_synthetic,
    }


def export_detections_geojson(detections: Sequence[Detection], output_path: Path) -> Path:
    """Write detections to an RFC 7946 GeoJSON FeatureCollection."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features = [_detection_to_geojson_feature(det) for det in detections]
    payload = {"type": "FeatureCollection", "features": features}
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def _detection_to_geojson_feature(det: Detection) -> dict[str, object]:
    """Serialize a Detection into a GeoJSON Feature with nullable Point geometry."""
    geometry: dict[str, object] | None = None
    if det.lat is not None and det.lon is not None:
        geometry = {"type": "Point", "coordinates": [det.lon, det.lat]}
    return {
        "type": "Feature",
        "geometry": geometry,
        "properties": {
            "detection_id": det.detection_id,
            "object_class": det.object_class,
            "track_id": det.track_id,
            "confidence": det.confidence,
            "bbox": list(det.bbox),
            "frame_index": det.frame_index,
            "timestamp_utc": det.timestamp_utc.isoformat(),
            "lat": det.lat,
            "lon": det.lon,
            "damage_level": det.damage_level.value,
            "is_synthetic": det.is_synthetic,
        },
    }


def export_annotated_video(
    frame_stream: Iterable[tuple[VideoFrame, Sequence[Detection]]],
    output_path: Path,
    fps: float,
) -> tuple[list[Detection], int, str]:
    """Stream frames, draw bounding boxes/track IDs, and encode H.264 MP4."""
    all_detections: list[Detection] = []
    writer: H264VideoWriter | None = None
    frames_written = 0
    codec = "none"
    try:
        for vframe, dets in frame_stream:
            if writer is None:
                h, w = vframe.frame_bgr.shape[:2]
                writer = H264VideoWriter(output_path, w, h, fps)
                codec = writer.codec
            annotated = draw_detections_on_frame(vframe.frame_bgr, dets)
            writer.write(annotated)
            all_detections.extend(dets)
            frames_written += 1
    finally:
        if writer is not None:
            writer.close()
    return all_detections, frames_written, codec


def export_all_artifacts(
    frame_stream: Iterable[tuple[VideoFrame, Sequence[Detection]]],
    output_dir: Path,
    fps: float,
) -> tuple[list[Detection], ExportResult]:
    """Export annotated MP4, detections.csv, and detections.geojson in one streaming pass."""
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "annotated.mp4"
    csv_path = output_dir / "detections.csv"
    geojson_path = output_dir / "detections.geojson"
    detections, frames_written, codec = export_annotated_video(frame_stream, video_path, fps)
    export_detections_csv(detections, csv_path)
    export_detections_geojson(detections, geojson_path)
    result = ExportResult(
        video_path=str(video_path),
        csv_path=str(csv_path),
        geojson_path=str(geojson_path),
        frames_written=frames_written,
        detection_count=len(detections),
        video_codec=codec,
    )
    return detections, result
