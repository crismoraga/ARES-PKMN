"""Universal player: a standing NPC that is the only blocker of an exit becomes a target again."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ares_u.universal.agent import UNBLOCK_RETALKS, UNBLOCK_TABU, UniversalAgent
from ares_u.universal.knowledge import KnowledgeBase
from ares_u.universal.model import FLOOR, WALL, Connection, MapInfo, Npc
from ares_u.universal.world import Target, bfs, blocking_npc

START = (1, 8)


def corridor() -> MapInfo:
    """A one-wide corridor (x=1, y=0..8) closed by walls, leaving north through the map edge."""
    grid = np.full((9, 3), WALL, dtype=np.int8)
    grid[:, 1] = FLOOR
    return MapInfo(key=(3, 30), width=3, height=9, grid=grid, warps=[],
                   connections=[Connection(direction="up", dest_map=(3, 31))], signs=[], name="route")


def test_blocking_npc_is_the_first_one_of_the_column() -> None:
    info = corridor()
    column = {(1, 6): 1, (1, 4): 6, (1, 2): 7}
    assert blocking_npc(info, START, set(), column, {(1, 0)}) == 1       # nearest to the player
    assert blocking_npc(info, (1, 5), set(), column, {(1, 0)}) == 6      # after the first one is behind us
    assert blocking_npc(info, START, set(), {}, {(1, 0)}) is None        # nobody in the way
    assert blocking_npc(info, START, {(1, 7)}, column, {(1, 0)}) is None  # a wall blocks it anyway
    assert blocking_npc(info, START, set(), {(1, 6): -1}, {(1, 0)}) is None  # a ghost: nothing to talk to


def test_blocking_npc_ignores_npcs_that_can_be_walked_around() -> None:
    grid = np.full((9, 3), FLOOR, dtype=np.int8)
    info = MapInfo(key=(3, 30), width=3, height=9, grid=grid, warps=[], connections=[], signs=[], name="wide")
    assert blocking_npc(info, START, set(), {(1, 6): 1}, {(1, 0)}) is None
    dist, _ = bfs(info, START, {(1, 6)}, {(1, 0)})
    assert (1, 0) in dist


class FakeAdapter:
    key = "stub"
    generation = 2
    frame_count = 0

    def __init__(self) -> None:
        self.waited = 0

    def wait(self, frames: int) -> None:
        self.waited += frames

    def dialog_open(self) -> bool:
        return False

    def in_battle(self) -> bool:
        return False

    def map_name(self, key: Any) -> str:
        return f"M{key[1]}"


def make_agent(tmp_path: Path) -> UniversalAgent:
    kb = KnowledgeBase.empty(tmp_path / "kb.json")
    return UniversalAgent(FakeAdapter(), kb, run_id="t", run_dir=tmp_path / "run",  # type: ignore[arg-type]
                          publish=False, use_brain=False)


def exit_target() -> Target:
    return Target(key=("conn", (3, 30), "up"), kind="new_map", value=1.0, goals={(1, 0): "up"})


def test_talked_npc_blocking_the_only_exit_is_targeted_again(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    info = corridor()
    npcs = [Npc(index=1, x=1, y=6, sprite=39), Npc(index=6, x=1, y=4, sprite=76)]
    agent.world.mem(info.key).talked[1] = agent.progress_events  # a post-battle chat already 'used' it
    dist, _ = bfs(info, START, {(1, 6), (1, 4)}, {(1, 0)})
    target = agent.blocker_target(info, npcs, START, [exit_target()], dist)
    assert target is not None and target.kind == "unblock" and target.npc == 1
    assert target.interact and target.goals[(1, 7)] == "up"
    # the exit is reachable (they walked away): no blocker
    dist, _ = bfs(info, START, set(), {(1, 0)})
    assert agent.blocker_target(info, [], START, [exit_target()], dist) is None


def test_remote_route_exit_also_counts_as_wanted(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    info = corridor()
    npcs = [Npc(index=1, x=1, y=6, sprite=39)]
    agent.unreached_exits = [{(1, 0): "up"}]
    dist, _ = bfs(info, START, {(1, 6)}, {(1, 0)})
    target = agent.blocker_target(info, npcs, START, [], dist)
    assert target is not None and target.npc == 1


def test_blocker_that_never_moves_is_retalked_then_awaited_then_tabu(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    info = corridor()
    npcs = [Npc(index=1, x=1, y=6, sprite=39)]
    dist, _ = bfs(info, START, {(1, 6)}, {(1, 0)})
    target = agent.blocker_target(info, npcs, START, [exit_target()], dist)
    assert target is not None
    for _ in range(UNBLOCK_RETALKS):
        assert agent.note_unblock(info, target)          # plain re-talk
        agent.after_unblock_talk(info, target)
    assert not agent.note_unblock(info, target)           # N talks, nothing moved: wait for scripted movement
    assert agent.ad.waited >= 300                         # type: ignore[attr-defined]
    assert agent.note_unblock(info, target)               # one last talk afterwards
    agent.after_unblock_talk(info, target)
    assert agent.is_tabu(target.key)                      # gave up with a timed tabu
    assert agent.blocker_target(info, npcs, START, [exit_target()], dist) is None
    agent.tick += UNBLOCK_TABU + 1
    assert not agent.is_tabu(target.key)


def test_blocker_that_steps_aside_resets_its_counters(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    info = corridor()
    dist, _ = bfs(info, START, {(1, 6)}, {(1, 0)})
    target = agent.blocker_target(info, [Npc(index=1, x=1, y=6, sprite=39)], START, [exit_target()], dist)
    assert target is not None
    for _ in range(UNBLOCK_RETALKS - 1):
        agent.after_unblock_talk(info, target)
    assert agent.unblock[(info.key, 1)]["tries"] == UNBLOCK_RETALKS - 1
    moved = [Npc(index=1, x=1, y=5, sprite=39)]            # still in the corridor, one cell further
    dist, _ = bfs(info, START, {(1, 5)}, {(1, 0)})
    again = agent.blocker_target(info, moved, START, [exit_target()], dist)
    assert again is not None and agent.unblock[(info.key, 1)]["tries"] == 0
