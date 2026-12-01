"""Universal player: robust Beta beliefs, milestone-only KB merging, frozen KB for transfer runs, story detour."""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import scripts.ares_u_universal as cli
from ares_u.universal.agent import DETOUR_BOOST, DETOUR_TICKS, UniversalAgent
from ares_u.universal.knowledge import SKILL_FLOOR, KnowledgeBase
from ares_u.universal.model import MonInfo, MoveInfo


def kb_with(tmp_path: Path) -> KnowledgeBase:
    return KnowledgeBase.empty(tmp_path / "kb.json")


def test_cold_start_belief_is_optimistic_and_updates() -> None:
    kb = KnowledgeBase.empty(Path("x.json"))
    assert kb.skill_belief("story_return") == 0.5
    kb.observe_skill("story_return", True, "rojo:0")
    assert kb.skill_belief("story_return") > 0.6


def test_one_long_stuck_phase_cannot_erase_a_learned_skill(tmp_path: Path) -> None:
    kb = kb_with(tmp_path)
    kb.observe_skill("story_return", True, "rojo:0")
    for _ in range(650):                                   # Rojo wandering for ages after its badge
        kb.observe_skill("story_return", False, "rojo:1")
    belief = kb.skill_belief("story_return")
    assert belief >= SKILL_FLOOR and belief > 0.25         # the failures of one phase are capped
    assert kb.skills["story_return"]["tries"] == 651        # lifetime counters stay exact
    # a skill that never worked is allowed to fall below the floor
    for n in range(8):
        kb.observe_skill("never", False, f"g:{n}")
    assert kb.skill_belief("never") < SKILL_FLOOR


def test_legacy_counters_are_read_through_the_cap(tmp_path: Path) -> None:
    kb = kb_with(tmp_path)
    kb.skills["story_return"] = {"tries": 652, "success": 1}   # the polluted knowledge.json of the Rojo run
    assert kb.skill_belief("story_return") >= SKILL_FLOOR
    kb.skills["story_return"] = {"tries": 652, "success": 0}
    assert kb.skill_belief("story_return") <= SKILL_FLOOR       # no success ever: no floor (one phase is capped)
    assert kb.skill_belief("story_return") > 0.0
    kb.save()
    again = KnowledgeBase.load(tmp_path / "kb.json")
    assert again.skills["story_return"] == {"tries": 652, "success": 0}
    again.observe_skill("story_return", True, "cristal:0")
    assert again.skill_belief("story_return") >= SKILL_FLOOR


def test_old_phases_weigh_less(tmp_path: Path) -> None:
    kb = kb_with(tmp_path)
    for n in range(3):
        kb.observe_skill("s", True, f"g:{n}")
    good = kb.skill_belief("s")
    for n in range(3, 8):
        kb.observe_skill("s", False, f"g:{n}")
    assert kb.skill_belief("s") < good
    assert len(kb.skills["s"]["phases"]) <= 8


class FakeAdapter:
    key = "stub"
    generation = 2
    frame_count = 1234

    def map_name(self, key: Any) -> str:
        return f"M{key[1]}"


def make_agent(tmp_path: Path, mode: str = "milestone") -> UniversalAgent:
    return UniversalAgent(FakeAdapter(), kb_with(tmp_path), run_id="t", run_dir=tmp_path / "run",  # type: ignore[arg-type]
                          publish=False, use_brain=False, kb_save=mode)


def test_kb_is_merged_only_at_milestones(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.kb.observe_skill("story_return", False, "g:0")
    agent.merge_kb()                                         # no milestone yet: nothing written
    assert not agent.kb.path.exists()
    agent.milestones["starter"] = {"frame": 10}
    agent.merge_kb()
    assert KnowledgeBase.load(agent.kb.path).skills["story_return"]["tries"] == 1
    agent.kb.observe_skill("story_return", False, "g:0")
    agent.merge_kb()                                         # same milestones: still the old content on disk
    assert KnowledgeBase.load(agent.kb.path).skills["story_return"]["tries"] == 1
    agent.milestones["violet"] = {"frame": 20}
    agent.merge_kb()
    assert KnowledgeBase.load(agent.kb.path).skills["story_return"]["tries"] == 2


def test_kb_save_never_and_always(tmp_path: Path) -> None:
    never = make_agent(tmp_path / "a", "never")
    never.milestones["x"] = {}
    never.merge_kb()
    assert not never.kb.path.exists()
    always = make_agent(tmp_path / "b", "always")
    always.merge_kb()
    assert always.kb.path.exists()


def test_transfer_runs_use_the_frozen_snapshot_unless_told_otherwise(tmp_path: Path, monkeypatch: Any) -> None:
    snap = tmp_path / "kb_rojo_snapshot.json"
    snap.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "SNAPSHOT_PATH", snap)

    def args(game: str, kb: str | None = None, sequence: int = 1) -> argparse.Namespace:
        return argparse.Namespace(game=game, kb=kb, sequence=sequence)
    assert cli.resolve_kb_path(args("cristal")) == snap
    assert cli.resolve_kb_path(args("rojo", sequence=2)) == snap
    assert cli.resolve_kb_path(args("rojo")) == Path(cli.DEFAULT_PATH)        # the live game keeps the live KB
    assert cli.resolve_kb_path(args("cristal", "live")) == Path(cli.DEFAULT_PATH)
    assert cli.resolve_kb_path(args("cristal", "other.json")) == Path("other.json")


# ---------------------------------------------------------------------- story detour
def mon(hp: int, pp: int) -> MonInfo:
    move = MoveInfo(move_id=1, name="m", type="normal", power=40, accuracy=100, pp=pp, max_pp=35)
    return MonInfo(species_id=1, national_dex=1, name="A", level=10, hp=hp, max_hp=30, types=("normal",), status="",
                   moves=(move,))


def snapshot(party: list[MonInfo], map_key: Any = (3, 30)) -> Any:
    able = sum(1 for m in party if m.hp > 0)
    return SimpleNamespace(party=party, party_hp_fraction=sum(m.hp for m in party) / (30 * len(party)),
                           able_count=able, map=map_key)


def test_detour_goes_to_the_map_with_the_most_story_and_overrides_a_plan(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    here = SimpleNamespace(key=(3, 30))
    agent.world.mem((3, 4)).visits = 2
    agent.world.mem((3, 4)).story = 5.0       # the lab of the professor
    agent.world.mem((3, 5)).visits = 1
    agent.world.mem((3, 5)).story = 1.0
    agent.world.mem((3, 6)).story = 9.0       # never visited: not a candidate
    agent.plan = {"dest": (3, 5), "since": 0}  # some unrelated trip
    agent.story_detour(here)                   # type: ignore[arg-type]
    assert agent.detour is not None and agent.detour["dest"] == (3, 4)
    assert agent.plan is not None and agent.plan["dest"] == (3, 4) and agent.plan["locked"]


def test_detour_boost_is_independent_of_story_return(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    for n in range(8):                                               # never worked in 8 phases: belief ~0
        agent.kb.observe_skill("story_return", False, f"g:{n}")
    assert agent.return_belief() < 0.2
    assert agent.detour_boost((3, 4)) == 1.0
    agent.detour = {"dest": (3, 4), "since": agent.tick, "arrived": False}
    assert agent.detour_boost((3, 4)) == DETOUR_BOOST
    assert agent.detour_boost((3, 5)) == 1.0
    agent.tick += DETOUR_TICKS + 1
    assert agent.detour_boost((3, 4)) == 1.0 and agent.detour is None   # expired


def test_heal_modes_do_not_outrank_the_detour_once_healthy(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    low_pp = snapshot([mon(30, 0)])
    assert agent.heal_wanted(low_pp)                       # normally: go to the Pokemon Center
    agent.detour = {"dest": (3, 4), "since": agent.tick, "arrived": False}
    assert not agent.heal_wanted(low_pp)                   # healthy enough: the story detour goes first
    assert agent.heal_wanted(snapshot([mon(5, 35)]))        # really hurt: healing still wins


def test_arriving_at_the_detour_map_makes_its_npcs_talkable_again(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    lab = agent.world.mem((3, 4))
    lab.talked.update({0: 3, 1: 3})
    agent.tabu[("npc", (3, 4), 0)] = agent.tick + 999
    agent.tabu[("npc", (3, 9), 0)] = agent.tick + 999
    agent.detour = {"dest": (3, 4), "since": agent.tick, "arrived": False}
    agent.update_detour(snapshot([mon(30, 35)], (3, 30)))     # still travelling
    assert lab.talked and agent.detour is not None
    agent.update_detour(snapshot([mon(30, 35)], (3, 4)))
    assert not lab.talked and not agent.is_tabu(("npc", (3, 4), 0)) and agent.is_tabu(("npc", (3, 9), 0))
    assert agent.detour is not None and agent.detour["arrived"]
    agent.update_detour(snapshot([mon(30, 35)], (3, 30)))     # left the lab afterwards: detour over
    assert agent.detour is None
