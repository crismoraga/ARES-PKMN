"""League: PFSP weighting, ratings/cycles, roster shipping and the paired test statistics."""
from __future__ import annotations

import numpy as np
import pytest

from ares_u.league.evaluation import difference_values, mean_ci, paired_difference, score_summary
from ares_u.league.pfsp import PayoffTable, distribution, pfsp_weights
from ares_u.league.ratings import bradley_terry, cycles
from ares_u.league.trainer import Roster, member_results, prune_snapshots


def test_pfsp_hard_weighting_prefers_hard_opponents() -> None:
    weights = pfsp_weights({"easy": 0.9, "even": 0.5, "hard": 0.1}, power=2.0, floor=0.0)
    assert weights["hard"] > weights["even"] > weights["easy"]
    assert weights["hard"] / weights["easy"] == pytest.approx((0.9 / 0.1) ** 2)
    assert sum(weights.values()) == pytest.approx(1.0)


def test_distribution_adds_self_share_and_sums_to_one() -> None:
    table = PayoffTable()
    for name in ("a", "b"):
        table.add(name)
    table.update([("a", 1.0)] * 20 + [("b", -1.0)] * 20)
    mix = distribution(table, ["a", "b"], self_share=0.2)
    assert mix["self"] == pytest.approx(0.2)
    assert sum(mix.values()) == pytest.approx(1.0)
    assert mix["b"] > mix["a"]  # the learner loses to b, so b is played more
    assert distribution(PayoffTable(), [], self_share=0.2) == {"self": 1.0}


def test_bradley_terry_orders_players_and_cycles_found() -> None:
    names = ["rock", "paper", "scissors", "weak"]
    score = np.full((4, 4), 0.5)
    for winner, loser in ((1, 0), (2, 1), (0, 2)):
        score[winner, loser], score[loser, winner] = 0.8, 0.2
    for strong in range(3):
        score[strong, 3], score[3, strong] = 0.9, 0.1
    games = np.full((4, 4), 100.0)
    np.fill_diagonal(games, 0)
    ratings = bradley_terry(score * games, games)
    assert int(np.argmin(ratings)) == 3
    found = cycles(score, games, names)
    assert found["count"] >= 1
    assert any(set(cycle) == {"rock", "paper", "scissors"} for cycle in found["examples"])


def test_roster_ships_each_member_once_and_evicts() -> None:
    roster = Roster(2)
    roster.add("a", {"archetype": "stall"})
    ship, keep = roster.shipment(0)
    assert set(ship) == {"a"} and keep == ["a"]
    assert roster.shipment(0)[0] == {}
    assert set(roster.shipment(1)[0]) == {"a"}
    roster.add("a", {"archetype": "setup"})  # replaced -> shipped again
    assert roster.shipment(0)[0]["a"]["archetype"] == "setup"
    ship, keep = roster.shipment(0, {"target": {"archetype": "pivot"}})
    assert set(ship) == {"target"} and set(keep) == {"a", "target"}
    ship, keep = roster.shipment(0)
    assert ship == {} and keep == ["a"]
    assert set(roster.shipment(0, {"target": {"archetype": "pivot"}})[0]) == {"target"}  # evicted, re-shipped


def test_prune_snapshots_keeps_newest() -> None:
    roster, table = Roster(1), PayoffTable()
    for name in ("greedy", "main@it10", "main@it20", "main@it30"):
        roster.add(name, {"archetype": "greedy"})
        table.add(name)
    assert prune_snapshots(roster, table, 2) == ["main@it10"]
    assert roster.names == ["greedy", "main@it20", "main@it30"]
    assert "main@it10" not in table.points


def test_member_results_skip_self_play() -> None:
    results = [{"stats": [{"opponent": "self", "outcome": 1}, {"opponent": "stall", "outcome": -1}]}]
    assert member_results(results) == [("stall", -1.0)]


def _records(outcomes: list[int], start: int = 0) -> list[dict[str, int]]:
    return [{"index": start + i, "outcome": o, "turns": 10} for i, o in enumerate(outcomes)]


def test_paired_statistics() -> None:
    first = _records([1, 1, 1, -1, 1, 0, 1, 1])
    second = _records([1, -1, -1, -1, 1, 0, -1, 1])
    diff = paired_difference(first, second)
    assert diff["mean"] == pytest.approx(0.375)
    assert diff["first"] == pytest.approx(0.8125) and diff["second"] == pytest.approx(0.4375)
    assert diff["mean"] == pytest.approx(np.mean(difference_values(first, second)))
    assert diff["n_pairs"] == 4 and diff["ci_low"] < diff["mean"] < diff["ci_high"]
    summary = score_summary(first)
    assert (summary["wins"], summary["losses"], summary["draws"]) == (6, 1, 1)
    assert summary["mean"] == pytest.approx(6.5 / 8)
    with pytest.raises(ValueError):
        difference_values(first, _records([1] * 8, start=100))
    ci = mean_ci(np.ones(10))
    assert ci["mean"] == 1.0 and ci["ci_low"] == pytest.approx(1.0)
