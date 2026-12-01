"""Resource planner: greedy assignment of response units to incident zones.

The planner is a pure function of its inputs. It never mutates the zones or
resources it is given, never exceeds a resource's ``available_units``, and
returns the same plan for the same input.

Method (a heuristic, not an optimal solver):
  1. Zones are served in descending priority order (ties broken by zone id).
  2. For each zone, ``compute_demand`` turns the detections in the zone into
     a number of units needed per resource type, using the thresholds in
     ``PlannerConfig``. These thresholds are hand-set defaults, not tuned.
  3. For each needed type, the available resources of that type are ranked
     by ETA to the zone centroid and drawn on until the need is met or the
     pool is empty. Anything left over is reported as ``UnmetDemand``.

Routing is injected through ``route_fn`` so this module does not depend on
the road-graph loader. If no route function is given, or it finds no path,
the planner falls back to a straight-line estimate and says so in the
assignment rationale.

Route points are ``(lat, lon)`` tuples.
"""

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from app.schemas import (
    Assignment,
    DamageLevel,
    IncidentZone,
    PriorityTier,
    Resource,
    ResourceStatus,
    ResourceType,
)

logger = logging.getLogger(__name__)

LatLon = tuple[float, float]

EARTH_RADIUS_KM = 6371.0088
MINUTES_PER_HOUR = 60.0
DISTANCE_DECIMALS = 3
ETA_DECIMALS = 1
MIN_ROUTE_POINTS = 2
STRAIGHT_LINE_SOURCE = "straight_line_estimate"

_TIER_ORDER = (
    PriorityTier.LOW,
    PriorityTier.MODERATE,
    PriorityTier.HIGH,
    PriorityTier.CRITICAL,
)
_DAMAGE_ORDER = (
    DamageLevel.NONE,
    DamageLevel.MINOR,
    DamageLevel.MODERATE,
    DamageLevel.SEVERE,
    DamageLevel.CRITICAL,
)
# Order in which needs are served inside one zone. UAV_RELAY is never
# requested by the demand rules, so it is not in this list.
_TYPE_ORDER = (
    ResourceType.MEDICAL,
    ResourceType.RESCUE,
    ResourceType.ENGINEERING,
    ResourceType.SHELTER,
    ResourceType.SUPPLY,
)
_NEED_REASON = {
    ResourceType.MEDICAL: "people detected in the zone",
    ResourceType.RESCUE: "people or flooding detected in the zone",
    ResourceType.ENGINEERING: "damaged buildings in the zone",
    ResourceType.SHELTER: "many people may need shelter",
    ResourceType.SUPPLY: "zone is in a high-priority tier",
}


@dataclass(frozen=True)
class PlannerConfig:
    """Hand-set demand thresholds and routing options (not tuned values)."""

    people_per_medical_unit: int = 5
    people_per_rescue_unit: int = 8
    people_per_shelter_unit: int = 25
    shelter_min_people: int = 10
    buildings_per_engineering_unit: int = 4
    max_units_per_type: int = 4
    rescue_min_tier: PriorityTier = PriorityTier.HIGH
    supply_min_tier: PriorityTier = PriorityTier.HIGH
    engineering_min_damage: DamageLevel = DamageLevel.MODERATE
    person_classes: frozenset[str] = frozenset({"person"})
    building_classes: frozenset[str] = frozenset({"building"})
    hazard_classes: frozenset[str] = frozenset({"flood", "flooded_area", "water", "debris"})
    detour_factor: float = 1.3
    max_eta_minutes: float | None = None
    allow_straight_line_fallback: bool = True


@dataclass(frozen=True)
class RoutePath:
    """A route from a resource to a zone centroid."""

    points: tuple[LatLon, ...]
    distance_km: float
    source: str


RouteFn = Callable[[LatLon, LatLon], RoutePath | None]


@dataclass(frozen=True)
class UnmetDemand:
    """Units a zone needed that the available pool could not supply."""

    zone_id: str
    resource_type: ResourceType
    units: int
    reason: str


@dataclass(frozen=True)
class PlanResult:
    """Assignments plus the units dispatched per assignment and any shortfall.

    ``Assignment`` has no unit-count field, so the count lives in ``units``
    (assignment_id -> units) and is also written into each rationale.
    """

    assignments: tuple[Assignment, ...]
    unmet: tuple[UnmetDemand, ...]
    units: dict[str, int] = field(default_factory=dict)


@dataclass
class _PlanContext:
    """Per-call working state. Created fresh for every ``plan_response``."""

    pool: dict[str, int]
    cache: dict[tuple[str, str], RoutePath]
    route_fn: RouteFn | None
    config: PlannerConfig


def haversine_km(a: LatLon, b: LatLon) -> float:
    """Great-circle distance in km between two (lat, lon) points."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    d_lat, d_lon = lat2 - lat1, lon2 - lon1
    h = math.sin(d_lat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * (math.sin(d_lon / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


def straight_line_route(origin: LatLon, dest: LatLon, detour_factor: float) -> RoutePath:
    """Estimate a route as the straight line scaled by a detour factor."""
    distance = haversine_km(origin, dest) * detour_factor
    return RoutePath((origin, dest), distance, STRAIGHT_LINE_SOURCE)


def _count_classes(classes: dict[str, int], names: frozenset[str]) -> int:
    """Sum detection counts whose class name (case-insensitive) is in names."""
    return sum(n for name, n in classes.items() if name.lower() in names)


def _ceil_div(count: int, per_unit: int) -> int:
    """Units needed for ``count`` items at ``per_unit`` items per unit."""
    return math.ceil(count / per_unit)


def compute_demand(zone: IncidentZone, config: PlannerConfig) -> dict[ResourceType, int]:
    """Translate a zone's detections into units needed per resource type."""
    people = _count_classes(zone.affected_classes, config.person_classes)
    buildings = _count_classes(zone.affected_classes, config.building_classes)
    hazards = _count_classes(zone.affected_classes, config.hazard_classes)
    tier = _TIER_ORDER.index(zone.priority_tier)
    damage = _DAMAGE_ORDER.index(zone.dominant_damage_level)
    demand: dict[ResourceType, int] = {}
    if people:
        demand[ResourceType.MEDICAL] = _ceil_div(people, config.people_per_medical_unit)
        demand[ResourceType.RESCUE] = _ceil_div(people, config.people_per_rescue_unit)
    elif hazards and tier >= _TIER_ORDER.index(config.rescue_min_tier):
        demand[ResourceType.RESCUE] = 1
    if people >= config.shelter_min_people:
        demand[ResourceType.SHELTER] = _ceil_div(people, config.people_per_shelter_unit)
    if buildings and damage >= _DAMAGE_ORDER.index(config.engineering_min_damage):
        demand[ResourceType.ENGINEERING] = _ceil_div(
            buildings, config.buildings_per_engineering_unit
        )
    if tier >= _TIER_ORDER.index(config.supply_min_tier):
        demand[ResourceType.SUPPLY] = 1
    cap = config.max_units_per_type
    return {rtype: min(units, cap) for rtype, units in demand.items()}


def _get_route(ctx: _PlanContext, resource: Resource, zone: IncidentZone) -> RoutePath:
    """Return a cached route, using the straight-line fallback if needed."""
    key = (resource.resource_id, zone.zone_id)
    if key in ctx.cache:
        return ctx.cache[key]
    origin = (resource.lat, resource.lon)
    dest = (zone.centroid_lat, zone.centroid_lon)
    route = None
    if ctx.route_fn is not None:
        try:
            route = ctx.route_fn(origin, dest)
        except Exception:  # route_fn is pluggable (e.g. graph search errors)
            logger.warning("route_fn failed for %s -> %s", key[0], key[1])
    if route is None or not math.isfinite(route.distance_km):
        route = straight_line_route(origin, dest, ctx.config.detour_factor)
    elif len(route.points) < MIN_ROUTE_POINTS:
        route = RoutePath((origin, dest), route.distance_km, route.source)
    ctx.cache[key] = route
    return route


def _eta_minutes(route: RoutePath, speed_kmh: float) -> float:
    """Travel time in minutes at a constant speed."""
    return route.distance_km / speed_kmh * MINUTES_PER_HOUR


def _rank_candidates(
    ctx: _PlanContext, zone: IncidentZone, candidates: Sequence[Resource]
) -> tuple[list[tuple[Resource, RoutePath, float]], int]:
    """Rank resources with units left by ETA; count those beyond max ETA."""
    ranked: list[tuple[Resource, RoutePath, float]] = []
    too_far = 0
    for resource in candidates:
        if ctx.pool.get(resource.resource_id, 0) <= 0:
            continue
        route = _get_route(ctx, resource, zone)
        if route.source == STRAIGHT_LINE_SOURCE and not ctx.config.allow_straight_line_fallback:
            too_far += 1
            continue
        eta = _eta_minutes(route, resource.speed_kmh)
        limit = ctx.config.max_eta_minutes
        if limit is not None and eta > limit:
            too_far += 1
            continue
        ranked.append((resource, route, eta))
    ranked.sort(key=lambda item: (item[2], item[0].resource_id))
    return ranked, too_far


def _build_rationale(
    zone: IncidentZone,
    rank: int,
    rtype: ResourceType,
    need: int,
    resource: Resource,
    route: RoutePath,
    eta: float,
    take: int,
) -> str:
    """Explain, in one paragraph, why this unit was sent to this zone."""
    if route.source == STRAIGHT_LINE_SOURCE:
        via = "a straight-line estimate (no road route available)"
    else:
        via = f"the {route.source} route"
    return (
        f"Zone {zone.zone_id} is ranked #{rank} (priority "
        f"{zone.priority_score:.2f}, {zone.priority_tier.value}). It needs "
        f"{need} {rtype.value} unit(s): {_NEED_REASON[rtype]}. Sent {take} "
        f"unit(s) from {resource.name}, the nearest available by ETA "
        f"({eta:.0f} min, {route.distance_km:.1f} km via {via}). "
        "Greedy heuristic with hand-set thresholds, not an optimal plan."
    )


def _make_assignment(
    zone: IncidentZone,
    rank: int,
    rtype: ResourceType,
    need: int,
    pick: tuple[Resource, RoutePath, float],
    take: int,
) -> Assignment:
    """Build the schema Assignment for one resource sent to one zone."""
    resource, route, eta = pick
    return Assignment(
        assignment_id=f"A-{zone.zone_id}-{resource.resource_id}",
        zone_id=zone.zone_id,
        resource_id=resource.resource_id,
        route=list(route.points),
        distance_km=round(route.distance_km, DISTANCE_DECIMALS),
        eta_minutes=round(eta, ETA_DECIMALS),
        priority_score=zone.priority_score,
        units=take,
        rationale=_build_rationale(zone, rank, rtype, need, resource, route, eta, take),
    )


def _serve(
    ctx: _PlanContext,
    zone: IncidentZone,
    rank: int,
    rtype: ResourceType,
    need: int,
    candidates: Sequence[Resource],
) -> tuple[list[tuple[Assignment, int]], UnmetDemand | None]:
    """Draw units for one (zone, type) need from the nearest resources."""
    ranked, too_far = _rank_candidates(ctx, zone, candidates)
    made: list[tuple[Assignment, int]] = []
    left = need
    for pick in ranked:
        if left <= 0:
            break
        take = min(left, ctx.pool[pick[0].resource_id])
        ctx.pool[pick[0].resource_id] -= take
        left -= take
        made.append((_make_assignment(zone, rank, rtype, need, pick, take), take))
    if left <= 0:
        return made, None
    reason = (
        "remaining units are beyond the ETA or route limits"
        if too_far
        else "no available units of this type left"
    )
    return made, UnmetDemand(zone.zone_id, rtype, left, reason)


def _build_pool(resources: Sequence[Resource]) -> dict[str, int]:
    """Units that can actually be dispatched, keyed by resource id."""
    ids = [r.resource_id for r in resources]
    if len(set(ids)) != len(ids):
        raise ValueError("resource_id values must be unique")
    return {
        r.resource_id: r.available_units
        for r in resources
        if r.status == ResourceStatus.AVAILABLE and r.available_units > 0
    }


def plan_response(
    zones: Sequence[IncidentZone],
    resources: Sequence[Resource],
    route_fn: RouteFn | None = None,
    config: PlannerConfig | None = None,
) -> PlanResult:
    """Assign available resources to incident zones, highest priority first."""
    ctx = _PlanContext(_build_pool(resources), {}, route_fn, config or PlannerConfig())
    by_type: dict[ResourceType, list[Resource]] = {}
    for resource in resources:
        by_type.setdefault(resource.resource_type, []).append(resource)
    assignments: list[Assignment] = []
    units: dict[str, int] = {}
    unmet: list[UnmetDemand] = []
    ordered = sorted(zones, key=lambda z: (-z.priority_score, z.zone_id))
    for rank, zone in enumerate(ordered, start=1):
        demand = compute_demand(zone, ctx.config)
        for rtype in _TYPE_ORDER:
            need = demand.get(rtype, 0)
            if need <= 0:
                continue
            made, short = _serve(ctx, zone, rank, rtype, need, by_type.get(rtype, []))
            for assignment, taken in made:
                assignments.append(assignment)
                units[assignment.assignment_id] = taken
            if short is not None:
                unmet.append(short)
    logger.info(
        "planned %d assignments for %d zones, %d unmet needs",
        len(assignments),
        len(ordered),
        len(unmet),
    )
    return PlanResult(tuple(assignments), tuple(unmet), units)
