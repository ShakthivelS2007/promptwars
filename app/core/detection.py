"""ONNX YOLOv8n detection, OpenCV video generator, and ByteTrack tracking."""

import ast
import logging
import math
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import onnxruntime as ort

from app.config import Settings
from app.core.tracker import ByteTracker, RawDetection, TrackedDetection
from app.schemas import DamageLevel, Detection

LOGGER = logging.getLogger(__name__)

COCO_DEFAULT_CLASS_MAP: dict[int, str] = {
    0: "person",
    2: "vehicle",
    5: "vehicle",
    7: "vehicle",
    8: "vehicle",
}
VEHICLE_LABEL_NAMES = frozenset({"car", "truck", "bus", "boat", "vehicle"})


@dataclass(frozen=True)
class VideoFrame:
    """Decoded video frame paired with its frame index and timestamp."""

    frame_index: int
    timestamp_sec: float
    frame_bgr: np.ndarray


@dataclass(frozen=True)
class _LetterboxResult:
    """Preprocessed model input tensor and coordinate inverse transform."""

    tensor: np.ndarray
    scale: float
    pad_x: float
    pad_y: float


def _parse_class_map(session: ort.InferenceSession) -> dict[int, str]:
    """Map model class indices to person, vehicle, and optional building labels."""
    metadata = session.get_modelmeta().custom_metadata_map
    raw_names = metadata.get("names")
    if not raw_names:
        return dict(COCO_DEFAULT_CLASS_MAP)
    parsed = ast.literal_eval(raw_names)
    if not isinstance(parsed, dict):
        return dict(COCO_DEFAULT_CLASS_MAP)
    return _map_label_dict(parsed)


def _map_label_dict(raw_labels: dict[int, str]) -> dict[int, str]:
    """Normalize checkpoint label names into target disaster-assessment classes."""
    class_map: dict[int, str] = {}
    for idx, label in raw_labels.items():
        norm = str(label).strip().lower()
        if norm == "person":
            class_map[int(idx)] = "person"
        elif norm in VEHICLE_LABEL_NAMES:
            class_map[int(idx)] = "vehicle"
        elif "building" in norm:
            class_map[int(idx)] = "building"
    return class_map or dict(COCO_DEFAULT_CLASS_MAP)


def _resolve_input_hw(session: ort.InferenceSession, default_size: int) -> tuple[int, int]:
    """Resolve (height, width) expected by the ONNX input tensor."""
    shape = session.get_inputs()[0].shape
    if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
        return int(shape[2]), int(shape[3])
    return default_size, default_size


def _letterbox_image(
    frame_bgr: np.ndarray,
    target_hw: tuple[int, int],
    pad_value: int,
) -> _LetterboxResult:
    """Resize and pad BGR frame to model dimensions, returning CHW float32 tensor."""
    src_h, src_w = frame_bgr.shape[:2]
    target_h, target_w = target_hw
    scale = min(target_w / src_w, target_h / src_h)
    new_w, new_h = int(round(src_w * scale)), int(round(src_h * scale))
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (target_w - new_w) / 2.0
    pad_y = (target_h - new_h) / 2.0
    canvas = np.full((target_h, target_w, 3), pad_value, dtype=np.uint8)
    top, left = int(round(pad_y)), int(round(pad_x))
    canvas[top : top + new_h, left : left + new_w] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.expand_dims(np.transpose(rgb, (2, 0, 1)), axis=0)
    return _LetterboxResult(tensor=tensor, scale=scale, pad_x=float(left), pad_y=float(top))


def _normalize_yolo_output(raw_output: np.ndarray) -> np.ndarray:
    """Normalize YOLOv8 ONNX output tensor into shape (num_anchors, 4 + num_classes)."""
    arr = np.squeeze(raw_output, axis=0)
    if arr.ndim != 2:
        raise ValueError(f"Unexpected YOLO ONNX output shape: {raw_output.shape}")
    if arr.shape[0] < arr.shape[1]:
        return arr.T
    return arr


def _unletterbox_box(
    cx: float,
    cy: float,
    w: float,
    h: float,
    lb: _LetterboxResult,
    frame_shape: tuple[int, int],
) -> tuple[float, float, float, float]:
    """Convert model-space xywh box back to clipped frame-space xyxy coordinates."""
    frame_h, frame_w = frame_shape
    x1 = max(0.0, min(float(frame_w), (cx - 0.5 * w - lb.pad_x) / lb.scale))
    y1 = max(0.0, min(float(frame_h), (cy - 0.5 * h - lb.pad_y) / lb.scale))
    x2 = max(0.0, min(float(frame_w), (cx + 0.5 * w - lb.pad_x) / lb.scale))
    y2 = max(0.0, min(float(frame_h), (cy + 0.5 * h - lb.pad_y) / lb.scale))
    return (x1, y1, x2, y2)


class OnnxYoloDetector:
    """CPU ONNXRuntime YOLOv8n detector supporting person, vehicle, and building."""

    def __init__(self, model_path: Path, settings: Settings) -> None:
        """Load ONNXRuntime session once for CPU inference."""
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found at {model_path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self._input_hw = _resolve_input_hw(self._session, settings.yolo_input_size)
        self._class_map = _parse_class_map(self._session)
        self._settings = settings
        LOGGER.info(
            "Loaded ONNX detector %s input_hw=%s classes=%s",
            model_path,
            self._input_hw,
            sorted(set(self._class_map.values())),
        )

    @property
    def supported_classes(self) -> set[str]:
        """Return normalized class names supported by the loaded checkpoint."""
        return set(self._class_map.values())

    def predict_frame(self, frame_bgr: np.ndarray) -> list[RawDetection]:
        """Run object detection on a single BGR frame and apply class-aware NMS."""
        lb = _letterbox_image(
            frame_bgr, self._input_hw, self._settings.yolo_letterbox_pad_value
        )
        outputs = self._session.run(None, {self._input_name: lb.tensor})
        preds = _normalize_yolo_output(outputs[0])
        candidates = self._filter_candidates(preds, lb, frame_bgr.shape[:2])
        return self._apply_nms(candidates)

    def _filter_candidates(
        self,
        preds: np.ndarray,
        lb: _LetterboxResult,
        frame_hw: tuple[int, int],
    ) -> list[RawDetection]:
        """Extract candidate detections above confidence threshold for target classes."""
        scores_matrix = preds[:, 4:]
        class_ids = np.argmax(scores_matrix, axis=1)
        confidences = scores_matrix[np.arange(len(preds)), class_ids]
        mask = confidences >= self._settings.detection_confidence_threshold
        results: list[RawDetection] = []
        for row, cls_id, conf in zip(preds[mask], class_ids[mask], confidences[mask], strict=True):
            label = self._class_map.get(int(cls_id))
            if label is None:
                continue
            bbox = _unletterbox_box(
                float(row[0]), float(row[1]), float(row[2]), float(row[3]), lb, frame_hw
            )
            results.append(RawDetection(bbox=bbox, confidence=float(conf), object_class=label))
        return results

    def _apply_nms(self, candidates: list[RawDetection]) -> list[RawDetection]:
        """Run OpenCV NMS per normalized object class."""
        kept: list[RawDetection] = []
        for label in {c.object_class for c in candidates}:
            group = [c for c in candidates if c.object_class == label]
            boxes = [
                [c.bbox[0], c.bbox[1], c.bbox[2] - c.bbox[0], c.bbox[3] - c.bbox[1]]
                for c in group
            ]
            scores = [c.confidence for c in group]
            indices = cv2.dnn.NMSBoxes(
                boxes,
                scores,
                self._settings.detection_confidence_threshold,
                self._settings.nms_iou_threshold,
            )
            for idx in np.array(indices, dtype=int).flatten().tolist():
                kept.append(group[idx])
        return kept


def load_detector_at_startup(settings: Settings) -> OnnxYoloDetector | None:
    """Load ONNX YOLOv8n detector once during application startup if weights exist."""
    if not settings.onnx_model_path.is_file():
        LOGGER.warning(
            "ONNX weights missing at %s; run scripts.download_weights before inference",
            settings.onnx_model_path,
        )
        return None
    return OnnxYoloDetector(settings.onnx_model_path, settings)


def _cap_resolution(frame_bgr: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    """Downscale frame proportionally if it exceeds maximum allowed dimensions."""
    height, width = frame_bgr.shape[:2]
    if width <= max_w and height <= max_h:
        return frame_bgr
    scale = min(max_w / width, max_h / height)
    target_w = max(2, int(round(width * scale)))
    target_h = max(2, int(round(height * scale)))
    return cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)


def _read_safe_fps(cap: cv2.VideoCapture, fallback_fps: float) -> float:
    """Return finite positive FPS from VideoCapture or fall back to config."""
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    return fps if math.isfinite(fps) and fps > 0.0 else fallback_fps


def resolve_effective_fps(video_path: Path, settings: Settings) -> float:
    """Read source video FPS with safe fallback to configured default FPS."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        return _read_safe_fps(cap, settings.default_video_fps)
    finally:
        cap.release()


def iter_video_frames(
    video_path: Path,
    settings: Settings,
    stride: int | None = None,
) -> Iterator[VideoFrame]:
    """Stream capped 1080p/60s video frames every Nth frame via OpenCV generator."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video stream: {video_path}")
    try:
        fps = _read_safe_fps(cap, settings.default_video_fps)
        max_frames = min(int(round(fps * settings.max_video_duration_s)), settings.max_video_frames)
        step = stride if stride is not None else settings.frame_stride
        yield from _yield_strided_frames(cap, fps, max_frames, step, settings)
    finally:
        cap.release()


def _yield_strided_frames(
    cap: cv2.VideoCapture,
    fps: float,
    max_frames: int,
    step: int,
    settings: Settings,
) -> Iterator[VideoFrame]:
    """Decode frames sequentially from VideoCapture, yielding every Nth capped frame."""
    frame_index = 0
    while frame_index < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index % step == 0:
            capped = _cap_resolution(frame, settings.max_video_width, settings.max_video_height)
            yield VideoFrame(
                frame_index=frame_index,
                timestamp_sec=frame_index / fps,
                frame_bgr=capped,
            )
        frame_index += 1


def _to_schema_detection(
    tracked: TrackedDetection,
    frame_index: int,
    timestamp_utc: datetime,
) -> Detection:
    """Convert internal TrackedDetection into public Pydantic Detection schema."""
    return Detection(
        detection_id=str(uuid4()),
        object_class=tracked.object_class,
        track_id=tracked.track_id,
        confidence=round(tracked.confidence, 4),
        bbox=tuple(round(v, 2) for v in tracked.bbox),
        frame_index=frame_index,
        timestamp_utc=timestamp_utc,
        lat=None,
        lon=None,
        damage_level=DamageLevel.NONE,
        is_synthetic=False,
    )


def detect_and_track_video(
    video_path: Path,
    detector: OnnxYoloDetector,
    settings: Settings,
    start_time_utc: datetime | None = None,
    stride: int | None = None,
) -> Iterator[tuple[VideoFrame, list[Detection]]]:
    """Stream strided video frames with YOLOv8n detections and ByteTrack IDs."""
    base_time = start_time_utc or datetime.now(tz=UTC)
    tracker = ByteTracker(
        track_thresh=settings.bytetrack_track_thresh,
        match_thresh=settings.bytetrack_match_thresh,
        track_buffer=settings.bytetrack_track_buffer,
        velocity_alpha=settings.bytetrack_velocity_alpha,
        velocity_damping=settings.bytetrack_velocity_damping,
    )
    for vframe in iter_video_frames(video_path, settings, stride=stride):
        raw_dets = detector.predict_frame(vframe.frame_bgr)
        tracked = tracker.update(raw_dets)
        ts = base_time + timedelta(seconds=vframe.timestamp_sec)
        schema_dets = [_to_schema_detection(item, vframe.frame_index, ts) for item in tracked]
        yield vframe, schema_dets
