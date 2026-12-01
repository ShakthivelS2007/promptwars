"""Tests for app.core.priority."""

from __future__ import annotations

import pytest

from app.core import priority
from app.core.priority import ZoneFeatures


def feats(zone_id=1, people=0, severity=0.0, vulnerable=0, inacc=0.0, age=0.0) -> ZoneFeatures:
    return ZoneFeatures(zone_id, people, severity, vulnerable, inacc, age)


def test_all_zero_features_score_zero():
    assert priority.score_zone(feats()).score == 0.0


def test_all_saturated_features_score_100():
    maxed = feats(people=999, severity=1.0, vulnerable=99, inacc=1.0, age=1e9)
    assert priority.score_zone(maxed).score == pytest.approx(100.0)


def test_breakdown_contributions_sum_to_score_and_weights_sum_to_one():
    result = priority.score_zone(feats(people=5, severity=0.5, vulnerable=1, inacc=0.3, age=600))
    assert sum(f.contribution for f in result.factors.values()) == pytest.approx(result.score)
    assert sum(f.weight for f in result.factors.values()) == pytest.approx(1.0)


def test_more_people_never_lowers_priority():
    scores = [priority.score_zone(feats(people=n)).score for n in (0, 1, 5, 20, 50)]
    assert scores == sorted(scores) and scores[-1] == scores[-2]  # saturates at the cap


def test_weights_are_normalised():
    doubled = {k: 2 * v for k, v in priority.DEFAULT_WEIGHTS.items()}
    f = feats(people=10, severity=0.4, inacc=0.5)
    assert priority.score_zone(f, doubled).score == pytest.approx(priority.score_zone(f).score)


@pytest.mark.parametrize(
    "weights",
    [
        {"people": 1.0},
        {**priority.DEFAULT_WEIGHTS, "people": -0.1},
        dict.fromkeys(priority.FACTORS, 0.0),
    ],
)
def test_invalid_weights_rejected(weights):
    with pytest.raises(ValueError):
        priority.score_zone(feats(), weights)


def test_invalid_caps_rejected():
    with pytest.raises(ValueError):
        priority.score_zone(feats(), people_cap=0)


def test_rank_orders_by_score_then_zone_id():
    ranked = priority.rank_zones([feats(3, people=2), feats(1, people=20), feats(2, people=2)])
    assert [s.zone_id for s in ranked] == [1, 2, 3]


def test_cut_off_zone_outranks_identical_accessible_zone():
    ranked = priority.rank_zones([feats(1, people=5, inacc=0.0), feats(2, people=5, inacc=1.0)])
    assert ranked[0].zone_id == 2


def test_explain_names_largest_contributors_only():
    text = priority.explain(priority.score_zone(feats(5, people=20, severity=1.0)), top_n=2)
    assert text.startswith("Zone 5:") and "people" in text and "severity" in text
    assert "staleness" not in text


def test_explain_with_nothing_contributing():
    assert "no contributing factors" in priority.explain(priority.score_zone(feats()))
