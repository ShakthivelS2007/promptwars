"""DamageAnalysisAgent: building damage levels and blocked roads."""

from collections import Counter

from app.agents.base import Narrator, PipelineState, StageReport, finish
from app.core import adapters, damage, spatial


class DamageAnalysisAgent:
    """Heuristic damage from hazard overlap; marks roads blocked by hazards.

    Hazard areas come only from debris detections plus ``state.extra_hazards``
    (for example a water-segmentation polygon). With neither, no damage is
    assessed and buildings keep the level they arrived with.
    """

    name = "DamageAnalysisAgent"

    def run(self, state: PipelineState, narrator: Narrator) -> StageReport:
        """Assess buildings, then remove hazard-blocked roads from the graph."""
        cfg = state.config
        buildings = adapters.building_inputs(
            state.detections, cfg.building_classes, cfg.building_radius_m
        )
        hazards = adapters.debris_hazards(
            state.detections, cfg.debris_classes, cfg.debris_radius_m
        ) + list(state.extra_hazards)
        if buildings and hazards:
            assessments = damage.assess_buildings(buildings, hazards)
            state.detections = adapters.apply_assessments(state.detections, assessments)
        else:
            assessments = []
            state.notes.append("No hazard areas available, so building damage was not assessed.")
        self._open_roads(state, hazards)
        levels = Counter(a.level.value for a in assessments)
        facts = {
            "buildings": len(buildings),
            "hazard_areas": len(hazards),
            "damage_levels": dict(levels),
            "blocked_roads": state.blocked_roads,
        }
        fallback = (
            f"Assessed {len(assessments)} of {len(buildings)} buildings against "
            f"{len(hazards)} hazard area(s) (heuristic overlap method). "
            f"{state.blocked_roads} road segment(s) blocked."
        )
        return finish(
            narrator,
            self.name,
            facts,
            "assess_damage",
            f"{len(buildings)} buildings, {len(hazards)} hazards",
            f"{len(assessments)} assessed, {state.blocked_roads} roads blocked",
            fallback,
        )

    @staticmethod
    def _open_roads(state: PipelineState, hazards: list) -> None:
        """Set ``state.open_graph`` with hazard-blocked edges removed."""
        if state.network is None:
            state.open_graph = None
            return
        blocked = set()
        if hazards:
            blocked = damage.find_blocked_roads(state.network.edges, hazards)
        state.blocked_roads = len(blocked)
        state.open_graph = spatial.remove_blocked(state.network.graph, blocked)
