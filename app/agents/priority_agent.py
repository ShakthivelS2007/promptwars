"""PrioritisationAgent: explainable priority score per zone."""

from app.agents.base import Narrator, PipelineState, StageReport, finish
from app.core import adapters, priority, spatial


class PrioritisationAgent:
    """Scores zones with the hand-set weights and builds schema IncidentZones."""

    name = "PrioritisationAgent"

    def run(self, state: PipelineState, narrator: Narrator) -> StageReport:
        """Score every core zone and store ranked ``IncidentZone`` models."""
        cfg = state.config
        features = [self._features(state, z) for z in state.core_zones]
        scores = {s.zone_id: s for s in priority.rank_zones(features)} if features else {}
        synthetic = any(d.is_synthetic for d in state.detections)
        zones = [
            adapters.build_incident_zone(
                z,
                scores[z.zone_id],
                state.zone_classes[z.zone_id],
                cfg.tier_thresholds,
                synthetic,
            )
            for z in state.core_zones
        ]
        zones.sort(key=lambda z: (-z.priority_score, z.zone_id))
        state.incident_zones = zones
        top = zones[0] if zones else None
        facts = {
            "zones": len(zones),
            "top_zone": top.zone_id if top else None,
            "top_tier": top.priority_tier.value if top else None,
        }
        fallback = (
            "No zones to rank."
            if top is None
            else f"{len(zones)} zone(s) ranked. Top: {top.zone_id} at "
            f"{top.priority_score:.2f} ({top.priority_tier.value}). "
            "Hand-set weights, not tuned; see each zone's breakdown."
        )
        return finish(
            narrator,
            self.name,
            facts,
            "score_zones",
            f"{len(features)} zones",
            f"{len(zones)} ranked",
            fallback,
        )

    @staticmethod
    def _features(state: PipelineState, zone: spatial.Zone) -> priority.ZoneFeatures:
        """Core features for one zone; inaccessibility is 0 without a road graph."""
        access = state.zone_access.get(zone.zone_id)
        return priority.ZoneFeatures(
            zone_id=zone.zone_id,
            n_people=zone.n_people,
            mean_severity=adapters.mean_severity(zone),
            n_vulnerable_nearby=state.zone_vulnerable.get(zone.zone_id, 0),
            inaccessibility=access.inaccessibility if access else 0.0,
            age_s=state.config.data_age_s,
        )
