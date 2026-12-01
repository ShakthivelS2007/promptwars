"""ImageInterpretationAgent: georeference detections and judge data quality."""

import logging
from collections import Counter
from collections.abc import Sequence
from datetime import timedelta

from app.agents.base import Narrator, PipelineState, StageReport, finish
from app.core import adapters
from app.schemas import Detection, Telemetry

logger = logging.getLogger(__name__)


def align_timestamps(
    detections: Sequence[Detection], telemetry: Sequence[Telemetry], slack_s: float
) -> tuple[list[Detection], float]:
    """Shift detection times onto the telemetry window if none overlap it.

    Returns the (possibly shifted) detections and the shift in seconds. The
    shift puts the earliest detection at the first telemetry row, which is an
    assumption: it is only right if the clip and the telemetry start together.
    """
    tel = [adapters.to_utc(t.timestamp_utc) for t in telemetry]
    start, end = min(tel), max(tel)
    slack = timedelta(seconds=slack_s)
    times = [adapters.to_utc(d.timestamp_utc) for d in detections]
    if any(start - slack <= t <= end + slack for t in times):
        return list(detections), 0.0
    shift = start - min(times)
    shifted = [
        d.model_copy(update={"timestamp_utc": t + shift})
        for d, t in zip(detections, times, strict=True)
    ]
    return shifted, shift.total_seconds()


def _georeference(state: PipelineState) -> list[Detection]:
    """Georeference detections, keeping their original timestamps."""
    aligned, shift = align_timestamps(
        state.detections, state.telemetry, state.config.timestamp_slack_s
    )
    if shift:
        state.notes.append(
            f"Detection times did not overlap telemetry; shifted by {shift:.0f} s "
            "assuming the clip and telemetry start together."
        )
    located = adapters.georeference_detections(aligned, state.telemetry, state.intrinsics)
    return [
        orig.model_copy(update={"lat": new.lat, "lon": new.lon})
        for orig, new in zip(state.detections, located, strict=True)
    ]


class ImageInterpretationAgent:
    """Fills lat/lon where possible and summarises detection quality."""

    name = "ImageInterpretationAgent"

    def run(self, state: PipelineState, narrator: Narrator) -> StageReport:
        """Georeference (if telemetry and intrinsics exist) and summarise."""
        total = len(state.detections)
        if state.telemetry and state.intrinsics and total:
            state.detections = _georeference(state)
        elif total:
            state.notes.append(
                "No telemetry or intrinsics given; using lat/lon already on detections."
            )
        located = sum(d.lat is not None and d.lon is not None for d in state.detections)
        low = sum(d.confidence < state.config.low_confidence for d in state.detections)
        classes = Counter(d.object_class for d in state.detections)
        unlocated = (total - located) / total if total else 0.0
        warn = unlocated > state.config.unlocated_warn_fraction
        if warn:
            state.notes.append(f"{total - located} of {total} detections could not be located.")
        facts = {
            "detections": total,
            "located": located,
            "low_confidence": low,
            "classes": dict(classes),
        }
        fallback = (
            f"{total} detections ({', '.join(f'{n} {c}' for c, n in classes.items())}); "
            f"{located} located on the ground, {low} below "
            f"{state.config.low_confidence:.0%} confidence."
        )
        if warn:
            fallback += " Many detections are unlocated: check telemetry and altitude."
        return finish(
            narrator,
            self.name,
            facts,
            "summarise_and_georeference",
            f"{total} detections",
            f"{located} located",
            fallback,
        )
