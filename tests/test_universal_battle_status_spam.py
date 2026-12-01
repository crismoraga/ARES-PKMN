"""Cristal, Union Cave: a Totodile with Bite/Water Gun spent kept using Leer on Onix for ever (57 blackouts).

Causes covered: the Gen 2 view did not report the foe's stat stages (so 'Leer: Defence -1' looked new every turn),
the brain had no memory of the Leers already used, and the low-PP heal ignored an empty Bite/Water Gun because
Rage still had PP. No emulator."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ares_u.brain.api import BattleView, MonView, MoveView
from ares_u.brain.brain import BattleBrain
from ares_u.universal.agent import UniversalAgent, attack_pp_fraction
from ares_u.universal.gen2 import Gen2Adapter
from ares_u.universal.knowledge import KnowledgeBase
from ares_u.universal.model import BattleInfo, MonInfo, MoveInfo, ScreenInfo, Snapshot

BITE, LEER, RAGE, WATER_GUN = 0, 1, 2, 3


def move(name: str, kind: str, power: int, pp: int) -> MoveView:
    category = "status" if power == 0 else ("special" if kind in ("water", "dark") else "physical")
    return MoveView(name, kind, power, 100, pp, category)


def view(pp_bite: int, pp_gun: int, enemy_stages: dict[str, int] | None = None, turn: int = 1) -> BattleView:
    me = MonView("TOTODILE", 158, 23, 38, 67, ("water",), "",
                 [move("MORDISCO", "dark", 60, pp_bite), move("MALICIOSO", "normal", 0, 21),
                  move("FURIA", "normal", 20, 18), move("PISTOLA AGUA", "water", 40, pp_gun)],
                 stats={"atk": 52, "def": 42, "spe": 35, "spa": 31, "spd": 33})
    foe = MonView("ONIX", 95, 11, 28, 28, ("rock", "ground"), "", [], stages=enemy_stages)
    return BattleView("cristal", 2, me, foe, [me], 0, False, can_switch=False, can_run=False, turn=turn)


def test_super_effective_attack_beats_leer() -> None:
    choice = BattleBrain().choose(view(25, 25))
    assert choice.kind == "move" and choice.index == WATER_GUN, choice.reason


def test_leer_is_not_repeated_without_stage_info() -> None:
    brain = BattleBrain()
    first = brain.choose(view(0, 0, turn=1))
    assert first.index in (LEER, RAGE)               # one Leer is allowed
    for turn in range(2, 6):
        choice = brain.choose(view(0, 0, turn=turn))
        assert choice.index == RAGE, (turn, choice.reason)


def test_leer_is_not_repeated_when_the_foe_is_already_lowered() -> None:
    choice = BattleBrain().choose(view(0, 0, enemy_stages={"def": -1}))
    assert choice.index == RAGE, choice.reason
    capped = BattleBrain().choose(view(0, 0, enemy_stages={"def": -6}))
    assert capped.index == RAGE, capped.reason


def test_leer_counter_resets_for_the_next_battle() -> None:
    brain = BattleBrain()
    for turn in (1, 2, 3):
        brain.choose(view(0, 0, turn=turn))
    brain.choose(view(25, 25, turn=1))               # new battle: turn counter restarted
    again = brain.choose(view(0, 0, turn=1))
    assert again.index in (LEER, RAGE)
    assert brain._drop_uses.get(("ONIX", 11, "TOTODILE"), 0) <= 1


def test_untracked_views_keep_the_old_behaviour() -> None:
    brain = BattleBrain()
    picks = {brain.choose(view(0, 0, turn=0)).index for _ in range(3)}
    assert len(picks) == 1                           # turn 0 (evaluation harness): stateless


def mon_info(pp_bite: int, pp_rage: int) -> MonInfo:
    moves = (MoveInfo(44, "MORDISCO", "dark", 60, 100, pp_bite, 25), MoveInfo(43, "MALICIOSO", "normal", 0, 100, 21, 30),
             MoveInfo(99, "FURIA", "normal", 20, 100, pp_rage, 20), MoveInfo(55, "PISTOLA AGUA", "water", 40, 100, 0, 25))
    return MonInfo(158, 158, "TOTODILE", 23, 38, 67, ("water",), "", moves)


def test_an_empty_main_attack_is_not_hidden_by_a_full_rage() -> None:
    assert attack_pp_fraction((mon_info(0, 18),)) < 0.15
    assert attack_pp_fraction((mon_info(25, 18),)) > 0.4


class Stub:
    key = "stub"
    generation = 2
    frame_count = 0


def test_battle_view_reports_the_foe_stages(tmp_path: Path) -> None:
    me, foe = mon_info(25, 18), mon_info(0, 0)
    me = MonInfo(**{**me.__dict__, "stats": {"atk": 5, "def": 5, "spe": 5, "spa": 5, "spd": 5},
                    "stages": {"atk": 0, "def": -2, "acc": -1}})
    foe = MonInfo(**{**foe.__dict__, "stages": {"atk": 0, "def": -6}})
    snap = Snapshot(frame=0, map=(0, 1), x=1, y=1, facing="down", mode="battle",
                    screen=ScreenInfo(lines=(), textbox=False, prompt=False, menu=None), party=(me,),
                    battle=BattleInfo(kind="trainer", me=me, enemy=foe, active_index=0), badges=0, money=0, bag=(),
                    event_flags=0, dex_owned=1)
    agent = UniversalAgent(Stub(), KnowledgeBase.empty(tmp_path / "kb.json"),  # type: ignore[arg-type]
                           run_id="t", run_dir=tmp_path / "run", publish=False, use_brain=False)
    result = agent.battle_view(snap)
    assert result.enemy.stages == {"atk": 0, "def": -6}
    assert result.me.stages == {"acc": -1}           # own stats already include the stat stages


def test_gen2_reads_stat_levels() -> None:
    adapter: Any = Gen2Adapter.__new__(Gen2Adapter)
    adapter.ram = lambda symbol, size=1, offset=0: bytes([7, 1, 7, 7, 7, 9, 7][:size])
    assert adapter._stages("wEnemyStatLevels") == {"atk": 0, "def": -6, "spe": 0, "spa": 0, "spd": 0, "acc": 2,
                                                   "eva": 0}
    adapter.ram = lambda symbol, size=1, offset=0: bytes(size)  # not in a battle: zeros
    assert adapter._stages("wEnemyStatLevels") == {}
