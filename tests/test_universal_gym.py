"""Universal player: gym director (badge goal, readiness, locked doors, low-PP heal), no emulator."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ares_u.universal.adapter import GameAdapter
from ares_u.universal.agent import GYM_VALUE, UniversalAgent, attack_pp_fraction
from ares_u.universal.knowledge import KnowledgeBase
from ares_u.universal.model import MonInfo, MoveInfo, ScreenInfo, Snapshot

NAMES = {1: "Ciudad Plateada", 2: "Gimnasio Plateada", 3: "Ciudad Verde", 4: "Gimnasio Verde", 5: "Ruta 2"}


class GymStub:
    key = "stub"
    generation = 1
    frame_count = 0
    settle_waits = 0
    settle_timeouts = 0

    def is_gym(self, key: Any) -> bool:
        return GameAdapter.is_gym(self, key)  # type: ignore[arg-type]

    def map_name(self, key: Any) -> str:
        return NAMES.get(key[1], f"M{key[1]}")


def mon(level: int, hp: int = 40, pp: int = 20) -> MonInfo:
    moves = (MoveInfo(33, "PLACAJE", "normal", 35, 95, pp, 35), MoveInfo(39, "LATIGO", "normal", 0, 100, 30, 30))
    return MonInfo(species_id=1, national_dex=7, name="SQUIRTLE", level=level, hp=hp, max_hp=40,
                   types=("water",), status="", moves=moves)


def snap(level: int = 15, badges: int = 0, hp: int = 40, pp: int = 20, where: int = 1) -> Snapshot:
    return Snapshot(frame=0, map=(0, where), x=1, y=1, facing="down", mode="overworld",
                    screen=ScreenInfo(lines=(), textbox=False, prompt=False, menu=None),
                    party=(mon(level, hp, pp),), battle=None, badges=badges, money=0, bag=(),
                    event_flags=0, dex_owned=1)


def make_agent(tmp_path: Path) -> UniversalAgent:
    agent = UniversalAgent(GymStub(), KnowledgeBase.empty(tmp_path / "kb.json"),  # type: ignore[arg-type]
                           run_id="t", run_dir=tmp_path / "run", publish=False, use_brain=False)
    # Viridian (old, its gym door seen) then Pewter (new, its gym door seen).
    for key, gym in (((0, 3), (0, 4)), ((0, 1), (0, 2))):
        memory = agent.world.mem(key)
        memory.visits = 1
        memory.warps[(5, 5)] = gym
        agent.world.mem(gym)
    return agent


def test_is_gym_uses_the_localized_label() -> None:
    stub = GymStub()
    assert stub.is_gym((0, 2)) and stub.is_gym((0, 4))
    assert not stub.is_gym((0, 1)) and not stub.is_gym((0, 5))


def test_newest_gym_is_the_goal_and_dominates_pending_values(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    assert agent.gym_candidates()[0] == (0, 2)       # Pewter's gym: discovered last
    agent.update_gym_goal(snap())
    assert agent.gym_goal == (0, 2)
    assert agent.map_pending_value((0, 2), heal_mode=False, train=False) == GYM_VALUE
    assert agent.map_pending_value((0, 2), heal_mode=True, train=False) < GYM_VALUE  # healing first


def test_gym_not_ready_until_level_reached(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.gym_need[(0, 2)] = 16                      # lost there: train to 16 first
    agent.update_gym_goal(snap(level=14))
    assert agent.gym_goal is None
    agent.update_gym_goal(snap(level=16))
    assert agent.gym_goal == (0, 2)


def test_locked_gym_waits_for_the_next_badge(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.gym_lock((0, 2), 0)                        # Pewter's door did not open with 0 badges
    agent.update_gym_goal(snap(badges=0))
    assert agent.gym_goal == (0, 4)                  # next newest open gym
    agent.gym_lock((0, 4), 0)
    agent.update_gym_goal(snap(badges=0))
    assert agent.gym_goal is None
    agent.update_gym_goal(snap(badges=1))            # a new badge: worth another try
    assert agent.gym_goal == (0, 2)


def test_low_pp_and_pre_gym_heal(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    assert attack_pp_fraction((mon(10, pp=3),)) < 0.15
    assert agent.need_heal(snap(pp=3))               # no damaging PP left: go to a Pokemon Center
    assert not agent.need_heal(snap(hp=28))          # 70% HP, no gym nearby
    agent.heal_spots.append({"map": (0, 1), "cell": [3, 3], "dir": "up"})
    agent.update_gym_goal(snap())
    agent.gym_cost, agent.heal_cost = 25, 200
    assert not agent.need_heal(snap(hp=28))          # healer far away: go as we are
    agent.heal_cost = 25
    assert agent.need_heal(snap(hp=28))              # gym close: arrive healed


def test_frozen_controls_trigger_interaction(tmp_path: Path) -> None:
    from ares_u.universal.agent import FROZEN_WALKS
    from ares_u.universal.model import DIRECTIONS

    class Frozen(GymStub):
        def __init__(self) -> None:
            self.pressed: list[str] = []

        def walk(self, direction: str) -> str:
            return "blocked"

        def face_and_press(self, direction: str) -> None:
            self.pressed.append(direction)

        def wait(self, frames: int) -> None:
            pass

        def press(self, button: str, hold: int = 4, release: int = 8) -> None:
            self.pressed.append(button)

        def dialog_open(self) -> bool:
            return len(self.pressed) >= 2   # the second object faced has something to say

        def in_battle(self) -> bool:
            return False

    stub = Frozen()
    agent = UniversalAgent(stub, KnowledgeBase.empty(tmp_path / "kb.json"),  # type: ignore[arg-type]
                           run_id="t", run_dir=tmp_path / "run", publish=False, use_brain=False)
    here = snap()
    info: Any = type("I", (), {"key": (0, 1), "inside": lambda self, x, y: True})()
    for i in range(FROZEN_WALKS - 1):
        agent.do_walk(DIRECTIONS[i % 4], here, info)
    assert not agent.anti_stuck(here, info) and stub.pressed == []  # not yet frozen
    agent.do_walk(DIRECTIONS[0], here, info)
    assert agent.anti_stuck(here, info)
    assert agent.frozen[1] == 0
    assert stub.pressed[:2] == list(DIRECTIONS[:2]) and agent.stats["frozen"] == 1


def test_gyms_older_than_the_last_badge_are_skipped(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.gyms_cleared.add((0, 2))                   # Pewter beaten; Viridian's door was seen before it
    assert agent.gym_candidates() == []
    agent.update_gym_goal(snap(badges=1))
    assert agent.gym_goal is None
