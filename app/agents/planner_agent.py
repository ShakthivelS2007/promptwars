"""ResponsePlannerAgent: assign resources to zones within available counts."""

from collections import Counter
from collections.abc import Sequence

from app.agents.base import Narrator, PipelineState, StageReport, finish
from app.core import adapters
from app.core.planner import PlanResult, plan_response
from app.schemas import Resource


def verify_capacity(plan: PlanResult, resources: Sequence[Resource]) -> None:
    """Raise ValueError if any resource is sent more units than it has."""
    capacity = {r.resource_id: r.available_units for r in resources}
    used: Counter[str] = Counter()
    for assignment in plan.assignments:
        used[assignment.resource_id] += plan.units[assignment.assignment_id]
    for resource_id, units in used.items():
        if units > capacity.get(resource_id, 0):
            raise ValueError(f"plan over-allocates resource {resource_id}")


class ResponsePlannerAgent:
    """Runs the greedy planner, then re-checks that no resource is overdrawn."""

    name = "ResponsePlannerAgent"

    def run(self, state: PipelineState, narrator: Narrator) -> StageReport:
        """Plan with road routes when a graph exists, else straight-line."""
        cfg = state.config
        route_fn = None
        if state.network is not None and state.open_graph is not None:
            route_fn = adapters.make_route_fn(
                state.network, state.open_graph, cfg.route_speed_kmh, cfg.max_snap_m
            )
        plan = plan_response(state.incident_zones, state.resources, route_fn, cfg.planner)
        verify_capacity(plan, state.resources)
        state.plan = plan
        unmet_units = sum(u.units for u in plan.unmet)
        dispatched = sum(plan.units.values())
        facts = {
            "assignments": len(plan.assignments),
            "units_dispatched": dispatched,
            "unmet_units": unmet_units,
            "road_routes": route_fn is not None,
        }
        fallback = (
            f"{len(plan.assignments)} assignment(s) dispatching {dispatched} unit(s); "
            f"{unmet_units} needed unit(s) could not be supplied. Greedy heuristic "
            "with hand-set thresholds; resource counts re-verified."
        )
        return finish(
            narrator,
            self.name,
            facts,
            "plan_response",
            f"{len(state.incident_zones)} zones, {len(state.resources)} resources",
            f"{len(plan.assignments)} assignments, {unmet_units} unmet",
            fallback,
        )
