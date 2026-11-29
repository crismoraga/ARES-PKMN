"""Defeat escalation must stay reachable when the boss roster is unknown (FireRed SILPH_GIOVANNI).

A prepared loss at lead L50 asked for L52 and, with no roster observed (the fight that
beat the team was the Silph Co. rival on 7F, not Giovanni's own map), neither the roster
cap nor the lone-lead support rule applied: the L51 lead was "not ready" for good while
five L9-12 team mates were never required to grow. The recommended level is the
fallback boss level, so the lead at or above it plus the margin is ready, and the
bench is trained (switch-in training) only up to the support floor.
"""
from __future__ import annotations

from typing import Any

from core.planner.readiness import RETRY_LEVEL_MARGIN, SUPPORT_LEVEL_GAP, CampaignPreparationPolicy

OBJECTIVE = "SILPH_GIOVANNI"
RECOMMENDED = 45  # htn_planner.py: SILPH_GIOVANNI level=45


def _mon(level: int) -> dict[str, Any]:
    return {"species": 3, "level": level, "hp": 150, "maxHP": 150, "moves": [75], "pp": [20]}


def _metadata(move: int) -> tuple[int, int]:
    return 0, 55


def _policy_after_the_two_losses() -> CampaignPreparationPolicy:
    policy = CampaignPreparationPolicy()
    policy.record_defeat(OBJECTIVE, 50, prepared=True)    # retry level 52 = lead + 2
    policy.record_defeat(OBJECTIVE, 51, prepared=False)   # a restore, no extra levels
    assert policy.records[OBJECTIVE].retry_level == 52
    return policy


def test_unknown_roster_caps_the_retry_level_at_recommended_plus_margin() -> None:
    policy = _policy_after_the_two_losses()
    party = [_mon(51)] + [_mon(level) for level in (9, 10, 10, 10, 12)]
    readiness = policy.assess(OBJECTIVE, RECOMMENDED, party, [], _metadata)
    assert readiness.target_level == RECOMMENDED + RETRY_LEVEL_MARGIN == 50
    assert 51 >= readiness.target_level
    # The lead meets the level target; what is missing is a second trained member.
    assert not readiness.ready and "second Pokemon" in readiness.reason
    assert f"L{RECOMMENDED - SUPPORT_LEVEL_GAP}" in readiness.reason


def test_bench_training_stops_at_the_support_floor() -> None:
    policy = _policy_after_the_two_losses()
    floor = RECOMMENDED - SUPPORT_LEVEL_GAP
    below = [_mon(51), _mon(floor - 1), _mon(10)]
    assert not policy.assess(OBJECTIVE, RECOMMENDED, below, [], _metadata).ready
    at_floor = [_mon(51), _mon(floor), _mon(10)]
    ready = policy.assess(OBJECTIVE, RECOMMENDED, at_floor, [], _metadata)
    assert ready.ready and ready.target_level == 50  # no L52 demand once the support exists


def test_a_known_roster_still_wins_over_the_recommended_level() -> None:
    policy = _policy_after_the_two_losses()
    party = [_mon(51), _mon(33)]  # support floor 41 - 8
    known = policy.assess(OBJECTIVE, RECOMMENDED, party, [], _metadata, roster_level=41)
    assert known.target_level == 46 and known.ready


def test_without_a_defeat_nothing_changes() -> None:
    policy = CampaignPreparationPolicy()
    readiness = policy.assess(OBJECTIVE, RECOMMENDED, [_mon(51)], [], _metadata)
    assert readiness.ready and readiness.target_level == 39  # ceil(45 * 0.85), no cap involved


def test_repeated_prepared_losses_cannot_push_the_target_past_the_cap() -> None:
    policy = CampaignPreparationPolicy()
    for level in (50, 52, 55, 58):
        policy.record_defeat(OBJECTIVE, level, prepared=True)
    assert policy.records[OBJECTIVE].retry_level > 55
    assert policy.assess(OBJECTIVE, RECOMMENDED, [_mon(51), _mon(40)], [], _metadata).target_level == 50
