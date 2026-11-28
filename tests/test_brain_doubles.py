"""Double battles in the Gen-3 adapter: per-slot move and target choice."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from ares_u.brain import gen3_adapter as g3
from ares_u.brain.brain import BattleBrain
from tests.test_brain_adapter import PARTY, FakeCatalog, battler


def test_doubles_score_prefers_ko_and_avoids_hitting_partner() -> None:
    ko = g3.DoublesEntry(1, 0, 0.6, 0.9, 1.0, "THUNDERSHOCK")
    chip = g3.DoublesEntry(0, 1, 0.65, 0.0, 0.2, "TACKLE")
    assert g3.best_doubles_entry([chip, ko], ally_exposed=False) == ko
    quake = g3.DoublesEntry(0, 2, 0.7, 0.0, 0.5, "EARTHQUAKE")
    safe = g3.DoublesEntry(0, 3, 0.62, 0.0, 0.5, "ROCK SLIDE")
    assert g3.best_doubles_entry([quake, safe], ally_exposed=True) == safe
    assert g3.best_doubles_entry([quake, safe], ally_exposed=False) == quake
    assert g3.best_doubles_entry([], ally_exposed=False) is None


class FakeBridge:
    def __init__(self, battlers: dict[int, Any], trainer: bool = True) -> None:
        self.battlers, self.trainer = battlers, trainer

    def is_in_battle(self) -> tuple[bool, bool]:
        return True, self.trainer

    def get_battle_pokemon(self, slot: int) -> Any:
        return self.battlers[slot]


def _controller(trainer: bool = True, forced: bool = False) -> tuple[Any, Any]:
    battlers = {0: battler(25, 20, 70, (84, 98)), 1: battler(74, 18, 60, (33,)), 3: battler(7, 18, 60, (55, 33)),
                2: battler(7, 20, 60, (55, 33))}
    controller = SimpleNamespace(bridge=FakeBridge(battlers, trainer), catalog=FakeCatalog(), knowledge=None,
                                 game="emerald", _battle_turns=1, desired_species=set(), owned_species=set(),
                                 _ares_battle_brain=BattleBrain("strategy"))
    mask = np.zeros((1, 9), dtype=bool)
    mask[0, :2] = not forced
    features = SimpleNamespace(action_mask=mask, switch_party_indices=(), target_mask=np.array([[True, True, False]]),
                               target_battlers=(1, 3, 2), active_party_index=0, forced_switch=forced, doubles=True,
                               acting_battler=0)
    return controller, features


def test_trainer_doubles_targets_the_weak_foe_with_the_right_move() -> None:
    controller, features = _controller()
    decision = g3.learned_battle_decision(controller, PARTY, features, controller.bridge.battlers[0],
                                          controller.bridge.battlers[1])
    assert decision is not None
    # Thundershock does nothing to Geodude (left) and is super effective on Squirtle (right).
    assert (decision.action, decision.index, decision.target) == ("move", 0, 1)
    live = controller.last_battle_choice
    assert live["doubles"] is True and live["target"] == 1 and live["source"] == "learned"


def test_doubles_defers_wild_and_replacements() -> None:
    controller, features = _controller(trainer=False)
    assert g3.learned_battle_decision(controller, PARTY, features, controller.bridge.battlers[0],
                                      controller.bridge.battlers[1]) is None
    assert controller.last_brain_deferral == "doubles_wild"
    controller, features = _controller(forced=True)
    assert g3.learned_battle_decision(controller, PARTY, features, controller.bridge.battlers[0],
                                      controller.bridge.battlers[1]) is None
    assert controller.last_brain_deferral == "doubles_replacement"


def test_refused_move_is_blocked_after_repeats() -> None:
    controller, features = _controller()
    features.doubles = False
    features.target_mask = np.array([[True, False, False]])
    me, foe = controller.bridge.battlers[0], controller.bridge.battlers[3]   # Pikachu vs Squirtle
    controller.bridge.frame_count = 1000
    picks = []
    for step in range(4):
        controller.bridge.frame_count += 45          # re-asked at once: the menu refused the move
        decision = g3.learned_battle_decision(controller, PARTY, features, me, foe)
        assert decision is not None
        picks.append(decision.index)
    assert picks[:3] == [0, 0, 0] and picks[3] == 1   # Thundershock refused (Disable) -> Quick Attack
    assert controller.last_battle_choice["blocked_moves"] == [0]
    me.hp -= 10                                        # a turn happened: the block is lifted
    controller.bridge.frame_count += 600
    assert g3.learned_battle_decision(controller, PARTY, features, me, foe).index == 0


def test_refusal_memory_ignores_normal_turns() -> None:
    memory = g3.RefusalMemory()
    for frame in (0, 600, 1200, 1800):                 # same HP (both missed) but a full turn apart
        assert memory.observe((1, 2, 3, 4, 0), frame) == set()
        memory.chose("move", 0)
