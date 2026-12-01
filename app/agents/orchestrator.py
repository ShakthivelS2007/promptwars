"""Runs the five agents in order with one retry, and records a reasoning trace."""

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from app.agents.base import Agent, Narrator, PipelineState, RuleNarrator, StageReport
from app.agents.damage_agent import DamageAnalysisAgent
from app.agents.image_agent import ImageInterpretationAgent
from app.agents.planner_agent import ResponsePlannerAgent
from app.agents.priority_agent import PrioritisationAgent
from app.agents.spatial_agent import SpatialReasoningAgent
from app.core.planner import UnmetDemand
from app.schemas import AgentTrace, Assignment, Detection, IncidentZone

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 2
MS_PER_S = 1000.0
DEFAULT_AGENTS: tuple[Agent, ...] = (
    ImageInterpretationAgent(),
    DamageAnalysisAgent(),
    SpatialReasoningAgent(),
    PrioritisationAgent(),
    ResponsePlannerAgent(),
)


class AgentFailure(RuntimeError):
    """An agent failed twice. The message is safe to show to clients."""


@dataclass(frozen=True)
class PipelineResult:
    """Everything a job needs to store and serve."""

    detections: tuple[Detection, ...]
    zones: tuple[IncidentZone, ...]
    assignments: tuple[Assignment, ...]
    unmet: tuple[UnmetDemand, ...]
    units: dict[str, int]
    traces: tuple[AgentTrace, ...]
    notes: tuple[str, ...]
    blocked_roads: int


def _attempt(agent: Agent, state: PipelineState, narrator: Narrator) -> StageReport:
    """Run an agent, retrying once. Raises AgentFailure after the second failure."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return agent.run(state, narrator)
        except Exception as exc:  # any agent bug must not leak to the client
            logger.exception("%s failed (attempt %d)", agent.name, attempt)
            if attempt == MAX_ATTEMPTS:
                raise AgentFailure(f"{agent.name} failed") from exc
    raise AgentFailure(f"{agent.name} failed")  # pragma: no cover


def _trace(
    state: PipelineState, agent: Agent, step: int, report: StageReport, ms: float
) -> AgentTrace:
    """Convert a StageReport to the schema trace entry."""
    return AgentTrace(
        trace_id=f"{state.job_id}-{step}",
        job_id=state.job_id,
        agent_name=agent.name,
        step_index=step,
        action=report.action,
        input_summary=report.input_summary,
        output_summary=report.output_summary,
        rationale=report.rationale,
        duration_ms=ms,
        timestamp_utc=datetime.now(UTC),
        is_heuristic=not report.used_llm,
    )


def run_pipeline(
    state: PipelineState,
    narrator: Narrator | None = None,
    agents: Sequence[Agent] = DEFAULT_AGENTS,
) -> PipelineResult:
    """Run agents in order and return typed results plus the reasoning trace."""
    narrator = narrator or RuleNarrator()
    traces: list[AgentTrace] = []
    for step, agent in enumerate(agents):
        started = time.perf_counter()
        report = _attempt(agent, state, narrator)
        elapsed_ms = (time.perf_counter() - started) * MS_PER_S
        traces.append(_trace(state, agent, step, report, elapsed_ms))
    plan = state.plan
    return PipelineResult(
        detections=tuple(state.detections),
        zones=tuple(state.incident_zones),
        assignments=plan.assignments if plan else (),
        unmet=plan.unmet if plan else (),
        units=dict(plan.units) if plan else {},
        traces=tuple(traces),
        notes=tuple(state.notes),
        blocked_roads=state.blocked_roads,
    )


def zones_geojson(zones: Sequence[IncidentZone]) -> dict[str, object]:
    """Zones as a GeoJSON FeatureCollection (GeoJSON uses lon, lat order)."""
    features = []
    for zone in zones:
        ring = [[lon, lat] for lat, lon in zone.polygon_coords]
        geometry = (
            {"type": "Polygon", "coordinates": [ring]}
            if len(ring) >= 4
            else {"type": "Point", "coordinates": [zone.centroid_lon, zone.centroid_lat]}
        )
        features.append(
            {
                "type": "Feature",
                "geometry": geometry,
                "properties": zone.model_dump(mode="json", exclude={"polygon_coords"}),
            }
        )
    return {"type": "FeatureCollection", "features": features}


def plan_json(result: PipelineResult) -> dict[str, object]:
    """The plan as JSON: assignments with unit counts, unmet demand and notes."""
    assignments = [
        {**a.model_dump(mode="json"), "units": result.units.get(a.assignment_id, 1)}
        for a in result.assignments
    ]
    unmet = [
        {
            "zone_id": u.zone_id,
            "resource_type": u.resource_type.value,
            "units": u.units,
            "reason": u.reason,
        }
        for u in result.unmet
    ]
    return {"assignments": assignments, "unmet": unmet, "notes": list(result.notes)}
