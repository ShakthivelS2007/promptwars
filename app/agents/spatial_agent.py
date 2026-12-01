"""SpatialReasoningAgent: zones, nearby facilities and road accessibility."""

from collections import Counter

from app.agents.base import Narrator, PipelineState, StageReport, finish
from app.core import adapters, spatial


class SpatialReasoningAgent:
    """Merges tracks, clusters zones, and measures access from available bases."""

    name = "SpatialReasoningAgent"

    def run(self, state: PipelineState, narrator: Narrator) -> StageReport:
        """Build core zones and fill per-zone class counts, access and facilities."""
        cfg = state.config
        core = adapters.to_core_detections(state.detections, cfg.building_classes)
        deduped = spatial.dedupe_tracks(core)
        state.core_zones = spatial.build_zones(deduped)
        bases = {r.resource_id: (r.lat, r.lon) for r in state.resources}
        for zone in state.core_zones:
            counts = Counter(deduped[i].object_class for i in zone.detection_indices)
            state.zone_classes[zone.zone_id] = dict(counts)
            near = spatial.facilities_within(
                zone.lat,
                zone.lon,
                state.facilities,
                cfg.vulnerable_radius_m,
                cfg.vulnerable_kinds,
            )
            state.zone_vulnerable[zone.zone_id] = len(near)
            state.zone_access[zone.zone_id] = self._access(state, zone, bases)
        cut_off = sum(1 for a in state.zone_access.values() if a is not None and not a.reachable)
        if state.network is None:
            state.notes.append("No road graph loaded; routes are straight-line estimates.")
        facts = {
            "detections_after_merge": len(deduped),
            "zones": len(state.core_zones),
            "zones_cut_off": cut_off,
            "blocked_roads": state.blocked_roads,
        }
        fallback = (
            f"{len(core)} located detections merged to {len(deduped)} by track, "
            f"clustered into {len(state.core_zones)} zone(s); {cut_off} zone(s) "
            f"cannot be reached by road from any base."
        )
        return finish(
            narrator,
            self.name,
            facts,
            "build_zones_and_access",
            f"{len(core)} located detections",
            f"{len(state.core_zones)} zones, {cut_off} cut off",
            fallback,
        )

    @staticmethod
    def _access(
        state: PipelineState, zone: spatial.Zone, bases: dict[str, tuple[float, float]]
    ) -> spatial.Accessibility | None:
        """Accessibility of one zone, or None without a road graph or bases."""
        if state.network is None or state.open_graph is None or not bases:
            return None
        return spatial.assess_access(
            state.network.graph,
            state.open_graph,
            state.network.index,
            bases,
            zone.lat,
            zone.lon,
            speed_kmh=state.config.route_speed_kmh,
        )
