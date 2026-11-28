"""Decision-time search (ares_u.brain.search) and the Gen-3 adapter deferrals it closes."""
from __future__ import annotations

import random
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ares_u.battle.env import BattleEnv
from ares_u.battle.tasks import battle_seed
from ares_u.battle.teams import default_dex, eval_team, species_pool
from ares_u.brain import gen3_adapter as g3
from ares_u.brain.brain import BattleBrain
from ares_u.brain.evaluate import opponent_spec, search_config
from ares_u.brain.search import BeliefSampler, DeterminizedSearch, SearchBrain, SearchConfig, leaf_value
from ares_u.brain.stadium_adapter import view_of
from tests.test_brain_adapter import FakeCatalog, battler, party_member
from tests.test_brain_doubles import FakeBridge


def _env(split: str = "gen1_train", pair: int = 0) -> BattleEnv:
    dex = default_dex()
    return BattleEnv(dex, eval_team(dex, split, pair, 0), eval_team(dex, split, pair, 1),
                     battle_seed("eval", split, pair, 0))


def test_belief_keeps_revealed_moves_and_uses_the_learnset() -> None:
    dex = default_dex()
    sampler = BeliefSampler(dex)
    species = species_pool(dex, 1)[0]
    learnable = set(dex.learnable(species, 50))
    rng = random.Random(3)
    for _ in range(20):
        moves = sampler.sample_moves(species, 50, [33], rng)
        assert moves[0] == 33 and 1 <= len(moves) <= 4 and len(set(moves)) == len(moves)
        assert set(moves[1:]) <= learnable
    spec = eval_team(dex, "gen1_train", 0, 1)[0]
    sampled = sampler.sample(spec, [], rng)
    assert sampled.species == spec.species and sampled.level == spec.level and min(sampled.stats) >= 1


def test_world_is_a_copy_and_hides_nothing_it_should_not_change() -> None:
    env = _env()
    brain = BattleBrain("strategy", load_policy=False)
    view = view_of(env, 0, env.legal(0))
    battle = brain.mapper.build(view, [1, 2]).battle
    before = [(f.spec.species, f.hp, tuple(f.move_ids)) for f in battle.sides[1].party]
    search = DeterminizedSearch(battle.dex, SearchConfig())
    pool = species_pool(battle.dex, 1)
    world = search.world(battle, [], random.Random(1), pool)
    assert [(f.spec.species, f.hp, tuple(f.move_ids)) for f in battle.sides[1].party] == before
    assert world.sides[1].party[0].spec.species == battle.sides[1].party[0].spec.species
    assert world.sides[1].party[0].hp == world.sides[1].party[0].max_hp  # full HP bar -> full HP
    assert all(f.spec.species in pool for f in world.sides[1].party[1:])
    assert [f.hp for f in world.sides[0].party] == [f.hp for f in battle.sides[0].party]


def test_leaf_value_sign() -> None:
    battle = _env().battle.clone(0)
    assert leaf_value(battle, 0) == pytest.approx(0.0)
    battle.sides[1].party[0].hp = 0
    assert leaf_value(battle, 0) > 0 > leaf_value(battle, 1)


def test_search_prefers_the_knockout_when_the_prior_is_flat() -> None:
    env = _env()
    battle = env.battle.clone(0)
    foe = battle.sides[1].party[0]
    foe.hp = 1  # any damaging move wins the exchange; a status move does not
    own = battle.sides[0].fighter
    damaging = [slot for slot, move in enumerate(own.move_ids) if battle.dex.moves[move].power > 1]
    assert damaging
    search = DeterminizedSearch(battle.dex, SearchConfig(budget_ms=None, max_worlds=4, foe_noise=0.0))
    actions = [slot for slot in battle.legal_actions(0) if slot < 4]
    result = search.search(battle, actions, {action: 0.0 for action in actions}, list(foe.move_ids),
                           random.Random(0))
    assert result.worlds == 4 and set(result.q) == set(actions)
    assert result.q[result.action] == max(result.q.values())  # flat prior: the best Q wins
    best_damaging = max(result.q[slot] for slot in damaging if slot in result.q)
    assert all(best_damaging >= value for slot, value in result.q.items() if slot not in damaging)


def test_search_brain_returns_a_legal_choice_within_budget() -> None:
    env = _env("gen2", 1)
    searcher = SearchBrain(BattleBrain("brain"), SearchConfig(budget_ms=40.0, min_worlds=1, max_worlds=50))
    legal = env.legal(0)
    view = view_of(env, 0, legal)
    started = time.perf_counter()
    choice = searcher.choose(view)
    elapsed = (time.perf_counter() - started) * 1000.0
    assert choice.kind in ("move", "switch")
    if choice.kind == "move":
        assert choice.index in (view.legal_moves or range(4))
    result = searcher.last_result
    if result is not None:  # searched: the budget stopped it well before 50 worlds
        assert result.worlds < 50 and any(key.startswith("busqueda:") for key in choice.scores)
        assert elapsed < 2000.0
    assert searcher.last_analysis is not None


def test_eval_specs() -> None:
    config = search_config("search_p1_w8_d4_n0.1")
    assert config["prior_weight"] == 1.0 and config["max_worlds"] == 8 and config["depth"] == 4
    assert config["foe_noise"] == 0.1 and config["budget_ms"] is None
    assert search_config("search_b100")["budget_ms"] == 100.0
    assert opponent_spec("stall", 8) == {"archetype": "stall"}
    assert opponent_spec("greedy", 8) == {"heuristic": "greedy"}
    assert "search" in opponent_spec("search", 8)


def test_search_env_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(g3.SEARCH_ENV, "on")
    assert g3.search_enabled()
    monkeypatch.setenv(g3.SEARCH_ENV, "off")
    assert not g3.search_enabled()
    controller = SimpleNamespace(_ares_battle_brain=BattleBrain("strategy"))
    assert g3._brain(controller) is controller._ares_battle_brain
    monkeypatch.setenv(g3.SEARCH_ENV, "1")
    monkeypatch.setenv(g3.SEARCH_MS_ENV, "80")
    searcher = g3._brain(controller)
    assert isinstance(searcher, SearchBrain) and searcher.config.budget_ms == 80.0
    assert searcher.brain is controller._ares_battle_brain


# ----------------------------------------------------------------------------- deferrals closed by this stream

class ScriptedBridge(FakeBridge):
    """A bridge whose gBattleTypeFlags say: wild, scripted (legendary / WILD_SCRIPTED)."""

    def __init__(self, battlers: dict[int, Any], flags: int) -> None:
        super().__init__(battlers, trainer=False)
        self.flags = flags
        self.memory_map = SimpleNamespace(battle_flags=0x1234)

    def read_u32(self, address: int) -> int:
        return self.flags


def _singles(flags: int) -> tuple[Any, Any]:
    battlers = {0: battler(25, 25, 70, (84, 98)), 1: battler(7, 20, 60, (55, 33))}
    controller = SimpleNamespace(bridge=ScriptedBridge(battlers, flags), catalog=FakeCatalog(), knowledge=None,
                                 game="firered", _battle_turns=1, desired_species=set(), owned_species=set(),
                                 native=True, _battle_escape_attempts=0,
                                 _last_directive={"mode": "EXECUTE_MILESTONE"}, _ares_battle_brain=BattleBrain("strategy"))
    mask = np.zeros((1, 9), dtype=bool)
    mask[0, :2] = True
    features = SimpleNamespace(action_mask=mask, switch_party_indices=(), target_mask=np.array([[True, False, False]]),
                               active_party_index=0, forced_switch=False, doubles=False)
    return controller, features


def test_scripted_wild_battle_is_fought_by_the_brain() -> None:
    party = [party_member(25, 70, (84, 98))]
    controller, features = _singles(flags=0)  # optional wild battle during a milestone: heuristic escapes
    assert g3.learned_battle_decision(controller, party, features, controller.bridge.battlers[0],
                                      controller.bridge.battlers[1]) is None
    assert controller.last_brain_deferral == "story_escape"
    controller, features = _singles(flags=1 << 17)  # WILD_SCRIPTED story encounter: fight
    decision = g3.learned_battle_decision(controller, party, features, controller.bridge.battlers[0],
                                          controller.bridge.battlers[1])
    assert decision is not None and decision.action == "move"
    assert controller.last_brain_deferral == ""
    controller, features = _singles(flags=(1 << 17) | 8)  # trainer bit: never "scripted wild"
    assert not g3._scripted(SimpleNamespace(bridge=ScriptedBridge({}, (1 << 17) | 8)))


def test_doubles_forced_replacement_picks_the_best_matchup() -> None:
    # Our left battler fainted; foes: Geodude (rock/ground) and Geodude. Bench: Pikachu (electric) vs Squirtle (water).
    battlers = {0: battler(25, 20, 0, (84, 98)), 1: battler(74, 18, 60, (33,)), 3: battler(74, 18, 60, (33,)),
                2: battler(7, 20, 60, (55, 33))}
    party = [party_member(25, 0, (84, 98)), party_member(7, 75, (55, 33)), party_member(25, 75, (84, 98)),
             party_member(7, 75, (55, 33))]
    controller = SimpleNamespace(bridge=FakeBridge(battlers, True), catalog=FakeCatalog(), knowledge=None,
                                 game="emerald", _battle_turns=3, desired_species=set(), owned_species=set(),
                                 _ares_battle_brain=BattleBrain("strategy"))
    mask = np.zeros((1, 9), dtype=bool)
    mask[0, 4:6] = True
    features = SimpleNamespace(action_mask=mask, switch_party_indices=(2, 3), target_mask=np.zeros((1, 3), dtype=bool),
                               target_battlers=(1, 3, 2), active_party_index=0, forced_switch=True, doubles=True,
                               acting_battler=0)
    decision = g3.learned_battle_decision(controller, party, features, battlers[0], battlers[1])
    assert decision is not None and decision.action == "switch"
    assert decision.index == 3  # Squirtle's Water Gun is super effective on both Geodude; Pikachu's Thundershock is not
    assert controller.last_battle_choice["doubles"] is True
