"""League archetypes: legal play on real battles and measurably different behaviour."""
from __future__ import annotations

from typing import Any

import pytest

from ares_u.league.archetypes import ARCHETYPES
from ares_u.league.behaviour import merge, profile
from ares_u.league.evaluation import scores
from ares_u.league.registry import describe, rival_spec
from ares_u.league.tasks import handle

BATTLES = 16
OFFSET = 40_000_000
FAST = [name for name in ARCHETYPES if name != "nash"]  # nash solves an LP per decision (slow)


def _play(name: str, opponent: str = "greedy", battles: int = BATTLES) -> list[dict[str, Any]]:
    task = {"type": "league_evaluate", "split": "gen1_train", "indices": list(range(OFFSET, OFFSET + battles)),
            "agent": rival_spec(name), "opponent": rival_spec(opponent)}
    result: list[dict[str, Any]] = handle(task, {"worker_id": 0})
    return result


def _rates(records: list[dict[str, Any]]) -> dict[str, float]:
    return profile(merge([{**r["agent"], "turns": int(r["turns"]), "battles": 1} for r in records]))


@pytest.fixture(scope="module")
def profiles() -> dict[str, dict[str, float]]:
    return {name: _rates(_play(name)) for name in FAST}


def test_catalogue_has_seven_styles_plus_baselines() -> None:
    styles = {"greedy", "stall", "setup", "pivot", "gambler", "disruptor", "nash"}
    assert styles <= set(ARCHETYPES)
    assert all(describe(name) != name for name in ARCHETYPES)


def test_every_archetype_finishes_battles(profiles: dict[str, dict[str, float]]) -> None:
    for name in FAST:
        assert profiles[name]["mean_turns"] > 1


def test_styles_show_their_signature(profiles: dict[str, dict[str, float]]) -> None:
    greedy = profiles["greedy"]
    assert profiles["stall"]["status_rate"] > greedy["status_rate"] + 0.03
    assert profiles["setup"]["setup_rate"] > greedy["setup_rate"] + 0.03
    assert profiles["pivot"]["switch_rate"] > greedy["switch_rate"] + 0.1
    assert profiles["disruptor"]["disrupt_rate"] > greedy["disrupt_rate"]
    assert greedy["switch_rate"] < 0.02


def test_random_is_weakest_against_greedy() -> None:
    assert float(scores(_play("random")).mean()) < float(scores(_play("greedy")).mean())


def test_nash_plays_legally_on_a_few_battles() -> None:
    records = _play("nash", battles=2)
    assert len(records) == 2 and all(r["turns"] > 1 for r in records)
