"""Building and road damage assessment (HEURISTIC fallback, clearly labelled).

Each building gets a damage score in [0, 1] from (a) the fraction of its footprint
covered by hazard polygons (flood / debris / affected area) and (b) an optional
before/after change score. The ``method`` field on every result says which
evidence was used, so the UI and README can label it honestly. A trained crop
classifier can replace ``assess_buildings`` later without changing callers.

All geometries are shapely objects in (lon, lat). Area *ratios* are preserved by
the small-area affine lon/lat scaling, so no projection is needed here.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely.geometry import LineString
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from app.core.geomath import buffer_point_m

DEFAULT_THRESHOLDS = (0.15, 0.40, 0.70)  # lower bounds of minor, major, destroyed
OVERLAP_WEIGHT = 0.6
CHANGE_WEIGHT = 0.4
DEBRIS_RADIUS_M = 10.0
PIXEL_MAX = 255.0

METHOD_OVERLAP_ONLY = "heuristic_overlap_only"
METHOD_OVERLAP_CHANGE = "heuristic_overlap_change"


class DamageLevel(StrEnum):
    """Ordered damage classes."""

    NONE = "none"
    MINOR = "minor"
    MAJOR = "major"
    DESTROYED = "destroyed"


SEVERITY: Mapping[DamageLevel, float] = {
    DamageLevel.NONE: 0.0,
    DamageLevel.MINOR: 1.0 / 3.0,
    DamageLevel.MAJOR: 2.0 / 3.0,
    DamageLevel.DESTROYED: 1.0,
}


@dataclass(frozen=True)
class BuildingInput:
    """A detected building footprint (lon/lat polygon) with optional change evidence."""

    building_id: Hashable
    footprint: BaseGeometry
    confidence: float = 1.0
    change_score: float | None = None  # 0 = unchanged, 1 = fully changed vs 'before'


@dataclass(frozen=True)
class DamageAssessment:
    """Damage result for one building."""

    building_id: Hashable
    level: DamageLevel
    score: float
    overlap_ratio: float
    change_score: float | None
    detection_confidence: float
    method: str


def mean_abs_change(before: NDArray[np.uint8], after: NDArray[np.uint8]) -> float:
    """Crude change score in [0, 1]: mean absolute pixel difference of aligned crops.

    Sensitive to lighting and misregistration; treat as weak evidence only.
    """
    if before.shape != after.shape:
        raise ValueError("before and after crops must have the same shape")
    diff = np.abs(before.astype(np.float64) - after.astype(np.float64))
    return float(np.clip(diff.mean() / PIXEL_MAX, 0.0, 1.0))


def classify(
    score: float, thresholds: tuple[float, float, float] = DEFAULT_THRESHOLDS
) -> DamageLevel:
    """Map a score in [0, 1] to a damage level using ascending lower bounds."""
    minor, major, destroyed = thresholds
    if not 0.0 < minor < major < destroyed < 1.0:
        raise ValueError("thresholds must be ascending and inside (0, 1)")
    if score >= destroyed:
        return DamageLevel.DESTROYED
    if score >= major:
        return DamageLevel.MAJOR
    if score >= minor:
        return DamageLevel.MINOR
    return DamageLevel.NONE


def _overlap_ratios(
    buildings: Sequence[BuildingInput], hazard: BaseGeometry
) -> NDArray[np.float64]:
    footprints = np.array([b.footprint for b in buildings], dtype=object)
    areas = shapely.area(footprints)
    covered = shapely.area(shapely.intersection(footprints, hazard))
    return np.divide(covered, areas, out=np.zeros_like(areas), where=areas > 0.0)


def _combine(overlap: float, change: float | None, w_overlap: float, w_change: float) -> float:
    if change is None:
        return overlap
    return (w_overlap * overlap + w_change * change) / (w_overlap + w_change)


def assess_buildings(
    buildings: Sequence[BuildingInput],
    hazards: Sequence[BaseGeometry],
    *,
    thresholds: tuple[float, float, float] = DEFAULT_THRESHOLDS,
    overlap_weight: float = OVERLAP_WEIGHT,
    change_weight: float = CHANGE_WEIGHT,
) -> list[DamageAssessment]:
    """Assess damage for each building against hazard polygons (lon/lat)."""
    if not buildings:
        return []
    hazard = unary_union(list(hazards))
    ratios = _overlap_ratios(buildings, hazard)
    results = []
    for building, ratio in zip(buildings, ratios, strict=True):
        score = float(
            np.clip(
                _combine(float(ratio), building.change_score, overlap_weight, change_weight),
                0.0,
                1.0,
            )
        )
        method = METHOD_OVERLAP_ONLY if building.change_score is None else METHOD_OVERLAP_CHANGE
        results.append(
            DamageAssessment(
                building_id=building.building_id,
                level=classify(score, thresholds),
                score=score,
                overlap_ratio=float(ratio),
                change_score=building.change_score,
                detection_confidence=building.confidence,
                method=method,
            )
        )
    return results


def find_blocked_roads(
    roads: Mapping[Hashable, LineString],
    hazards: Sequence[BaseGeometry],
    debris_points: Sequence[tuple[float, float]] = (),
    *,
    debris_radius_m: float = DEBRIS_RADIUS_M,
) -> set[Hashable]:
    """Keys of road segments that touch a hazard polygon or a debris detection.

    ``debris_points`` are (lon, lat); each is buffered by ``debris_radius_m``.
    Heuristic: a road is treated as impassable if ANY part of it is affected.
    """
    discs = [buffer_point_m(lon, lat, debris_radius_m) for lon, lat in debris_points]
    blocker = unary_union([*hazards, *discs])
    if blocker.is_empty or not roads:
        return set()
    keys = list(roads)
    shapely.prepare(blocker)
    hit = shapely.intersects(np.array([roads[k] for k in keys], dtype=object), blocker)
    return {key for key, flag in zip(keys, hit, strict=True) if flag}
