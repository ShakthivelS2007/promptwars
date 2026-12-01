"""Lightweight NumPy/SciPy ByteTrack multi-object tracker."""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class RawDetection:
    """Single-frame object detection prior to track assignment."""

    bbox: tuple[float, float, float, float]
    confidence: float
    object_class: str


@dataclass
class TrackedDetection:
    """Detection enriched with a persistent ByteTrack identifier."""

    bbox: tuple[float, float, float, float]
    confidence: float
    object_class: str
    track_id: int


@dataclass
class _TrackState:
    """Internal constant-velocity track state."""

    track_id: int
    bbox: np.ndarray
    confidence: float
    object_class: str
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    age_since_update: int = 0
    hits: int = 1
    is_active: bool = True

    def predict(self, velocity_damping: float) -> None:
        """Advance bounding box center using damped velocity."""
        self.bbox[0] += self.velocity[0]
        self.bbox[1] += self.velocity[1]
        self.bbox[2] += self.velocity[0]
        self.bbox[3] += self.velocity[1]
        self.velocity *= velocity_damping
        self.age_since_update += 1

    def update(self, bbox: np.ndarray, confidence: float, alpha: float) -> None:
        """Update track position and smoothed velocity from matched detection."""
        prev_cx = 0.5 * (self.bbox[0] + self.bbox[2])
        prev_cy = 0.5 * (self.bbox[1] + self.bbox[3])
        new_cx = 0.5 * (bbox[0] + bbox[2])
        new_cy = 0.5 * (bbox[1] + bbox[3])
        obs_vel = np.array([new_cx - prev_cx, new_cy - prev_cy], dtype=np.float32)
        self.velocity = alpha * obs_vel + (1.0 - alpha) * self.velocity
        self.bbox = bbox.astype(np.float32, copy=True)
        self.confidence = confidence
        self.age_since_update = 0
        self.hits += 1
        self.is_active = True


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two (N, 4) and (M, 4) xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def _match_tracks(
    tracks: list[_TrackState],
    detections: list[RawDetection],
    min_iou: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Assign detections to tracks via Hungarian matching on class-gated IoU."""
    if not tracks or not detections:
        return [], list(range(len(tracks))), list(range(len(detections)))
    track_boxes = np.stack([t.bbox for t in tracks], axis=0)
    det_boxes = np.array([d.bbox for d in detections], dtype=np.float32)
    iou = compute_iou_matrix(track_boxes, det_boxes)
    cost = 1.0 - iou
    for ti, track in enumerate(tracks):
        for di, det in enumerate(detections):
            if track.object_class != det.object_class:
                cost[ti, di] = 1.0
    row_idx, col_idx = linear_sum_assignment(cost)
    return _filter_assignments(row_idx, col_idx, iou, cost, len(tracks), len(detections), min_iou)


def _filter_assignments(
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    iou: np.ndarray,
    cost: np.ndarray,
    num_tracks: int,
    num_dets: int,
    min_iou: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Filter linear assignment pairs by IoU threshold and class match."""
    matches: list[tuple[int, int]] = []
    matched_t: set[int] = set()
    matched_d: set[int] = set()
    for r, c in zip(row_idx.tolist(), col_idx.tolist(), strict=True):
        if cost[r, c] < 1.0 and iou[r, c] >= min_iou:
            matches.append((r, c))
            matched_t.add(r)
            matched_d.add(c)
    unmatched_t = [i for i in range(num_tracks) if i not in matched_t]
    unmatched_d = [i for i in range(num_dets) if i not in matched_d]
    return matches, unmatched_t, unmatched_d


class ByteTracker:
    """Two-stage IoU/motion ByteTrack tracker producing stable track IDs."""

    def __init__(
        self,
        track_thresh: float,
        match_thresh: float,
        track_buffer: int,
        velocity_alpha: float = 0.5,
        velocity_damping: float = 0.7,
    ) -> None:
        """Initialize ByteTracker with thresholds from configuration."""
        self._track_thresh = track_thresh
        self._min_iou = max(0.0, 1.0 - match_thresh)
        self._track_buffer = track_buffer
        self._velocity_alpha = velocity_alpha
        self._velocity_damping = velocity_damping
        self._tracks: list[_TrackState] = []
        self._next_track_id = 1

    def update(self, detections: list[RawDetection]) -> list[TrackedDetection]:
        """Update tracks with current frame detections and return tracked objects."""
        for track in self._tracks:
            track.predict(self._velocity_damping)
        high_dets = [d for d in detections if d.confidence >= self._track_thresh]
        low_dets = [d for d in detections if d.confidence < self._track_thresh]
        results = self._associate_two_stage(high_dets, low_dets)
        self._prune_expired_tracks()
        return results

    def _associate_two_stage(
        self,
        high_dets: list[RawDetection],
        low_dets: list[RawDetection],
    ) -> list[TrackedDetection]:
        """Run high-score then low-score association and spawn new tracks."""
        results: list[TrackedDetection] = []
        matches_1, unmatched_t1, unmatched_high = _match_tracks(
            self._tracks, high_dets, self._min_iou
        )
        for ti, di in matches_1:
            results.append(self._apply_match(self._tracks[ti], high_dets[di]))
        rem_active = [self._tracks[i] for i in unmatched_t1 if self._tracks[i].is_active]
        matches_2, _, _ = _match_tracks(rem_active, low_dets, self._min_iou)
        for ti, di in matches_2:
            results.append(self._apply_match(rem_active[ti], low_dets[di]))
        for di in unmatched_high:
            results.append(self._create_track(high_dets[di]))
        return results

    def _apply_match(self, track: _TrackState, det: RawDetection) -> TrackedDetection:
        """Update matched track and convert to TrackedDetection."""
        track.update(np.array(det.bbox, dtype=np.float32), det.confidence, self._velocity_alpha)
        return TrackedDetection(
            bbox=det.bbox,
            confidence=det.confidence,
            object_class=det.object_class,
            track_id=track.track_id,
        )

    def _create_track(self, det: RawDetection) -> TrackedDetection:
        """Spawn a new track for an unmatched high-confidence detection."""
        track_id = self._next_track_id
        self._next_track_id += 1
        state = _TrackState(
            track_id=track_id,
            bbox=np.array(det.bbox, dtype=np.float32),
            confidence=det.confidence,
            object_class=det.object_class,
        )
        self._tracks.append(state)
        return TrackedDetection(
            bbox=det.bbox,
            confidence=det.confidence,
            object_class=det.object_class,
            track_id=track_id,
        )

    def _prune_expired_tracks(self) -> None:
        """Mark unmatched tracks inactive and drop expired tracks."""
        kept: list[_TrackState] = []
        for track in self._tracks:
            if track.age_since_update > 0:
                track.is_active = False
            if track.age_since_update <= self._track_buffer:
                kept.append(track)
        self._tracks = kept
