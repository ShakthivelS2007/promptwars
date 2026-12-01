"""Explainable priority scoring for incident zones.

score (0-100) = 100 * sum_i( w_i * f_i ) / sum_i( w_i ), where each factor f_i is
normalised to [0, 1]. Every factor's raw value, normalised value, weight and point
contribution is returned, so the ranking can be explained line by line.

Factors: people, severity, vulnerable (facilities nearby), inaccessibility, staleness.
Weights and caps are arguments; pass the values from ``config.py``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

FACTORS = ("people", "severity", "vulnerable", "inaccessibility", "staleness")
DEFAULT_WEIGHTS: Mapping[str, float] = {
    "people": 0.30,
    "severity": 0.25,
    "vulnerable": 0.15,
    "inaccessibility": 0.20,
    "staleness": 0.10,
}
PEOPLE_CAP = 20  # this many people (or more) saturates the people factor
VULNERABLE_CAP = 3  # this many vulnerable facilities nearby saturates that factor
MAX_AGE_S = 1800.0  # data this old (or older) saturates staleness
SCORE_MAX = 100.0


@dataclass(frozen=True)
class ZoneFeatures:
    """Inputs for scoring one zone."""

    zone_id: int
    n_people: int
    mean_severity: float  # 0-1
    n_vulnerable_nearby: int
    inaccessibility: float  # 0-1
    age_s: float  # seconds since the zone's data was last updated


@dataclass(frozen=True)
class FactorBreakdown:
    """One factor's contribution to a score."""

    raw: float
    normalised: float
    weight: float  # normalised so all weights sum to 1
    contribution: float  # points out of 100


@dataclass(frozen=True)
class PriorityScore:
    """Priority score with its full explanation."""

    zone_id: int
    score: float
    factors: Mapping[str, FactorBreakdown]


def _normalise_weights(weights: Mapping[str, float]) -> dict[str, float]:
    if set(weights) != set(FACTORS):
        raise ValueError(f"weights must have exactly these keys: {FACTORS}")
    if any(w < 0 for w in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError("weights must be non-negative with a positive sum")
    total = sum(weights.values())
    return {name: weights[name] / total for name in FACTORS}


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def score_zone(
    features: ZoneFeatures,
    weights: Mapping[str, float] = DEFAULT_WEIGHTS,
    *,
    people_cap: int = PEOPLE_CAP,
    vulnerable_cap: int = VULNERABLE_CAP,
    max_age_s: float = MAX_AGE_S,
) -> PriorityScore:
    """Score one zone and return the per-factor breakdown."""
    if min(people_cap, vulnerable_cap) <= 0 or max_age_s <= 0:
        raise ValueError("caps must be positive")
    w = _normalise_weights(weights)
    raw = {
        "people": float(features.n_people),
        "severity": features.mean_severity,
        "vulnerable": float(features.n_vulnerable_nearby),
        "inaccessibility": features.inaccessibility,
        "staleness": features.age_s,
    }
    norm = {
        "people": _clip01(features.n_people / people_cap),
        "severity": _clip01(features.mean_severity),
        "vulnerable": _clip01(features.n_vulnerable_nearby / vulnerable_cap),
        "inaccessibility": _clip01(features.inaccessibility),
        "staleness": _clip01(features.age_s / max_age_s),
    }
    factors = {
        name: FactorBreakdown(raw[name], norm[name], w[name], SCORE_MAX * w[name] * norm[name])
        for name in FACTORS
    }
    return PriorityScore(features.zone_id, sum(f.contribution for f in factors.values()), factors)


def rank_zones(
    zones: Sequence[ZoneFeatures],
    weights: Mapping[str, float] = DEFAULT_WEIGHTS,
    **caps: float,
) -> list[PriorityScore]:
    """Score all zones, highest priority first (ties broken by zone_id)."""
    scored = [score_zone(z, weights, **caps) for z in zones]
    return sorted(scored, key=lambda s: (-s.score, s.zone_id))


def explain(score: PriorityScore, top_n: int = 3) -> str:
    """One-line, deterministic explanation naming the largest contributors."""
    ranked = sorted(score.factors.items(), key=lambda item: -item[1].contribution)
    parts = [
        f"{name} {f.contribution:.1f} pts (raw {f.raw:g})"
        for name, f in ranked[:top_n]
        if f.contribution > 0
    ]
    drivers = ", ".join(parts) if parts else "no contributing factors"
    return f"Zone {score.zone_id}: {score.score:.1f}/100, driven by {drivers}"
