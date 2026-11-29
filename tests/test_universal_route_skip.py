"""Universal player: unusable first hops (dead door cell, tabu, guard lock) must not take routes down with them,
and long tabus / exit failure counts are lifted by an amnesty (new badge, stuck level 3)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ares_u.universal.agent import AMNESTY_KEEP, FAIL_TABU_DOUBLINGS, UniversalAgent
from ares_u.universal.knowledge import KnowledgeBase
from ares_u.universal.model import FLOOR, WALL, WARP_CELL, MapInfo, Snapshot, ScreenInfo, Warp
from ares_u.universal.world import World, bfs

GATE, FOREST, ROUTE = (0, 50), (0, 51), (0, 13)


def gate_map() -> MapInfo:
    """8x8 gate house: both north door cells are warps to the forest, the west one (4, 0) is a dead cell."""
    grid = np.full((8, 8), FLOOR, dtype=np.int8)
    grid[0, :] = WALL
    grid[0, 4] = grid[0, 5] = WARP_CELL
    grid[7, 3] = WARP_CELL
    warps = [Warp(x=4, y=0, dest_map=FOREST, dest_index=0), Warp(x=5, y=0, dest_map=FOREST, dest_index=0),
             Warp(x=3, y=7, dest_map=ROUTE, dest_index=0)]
    return MapInfo(key=GATE, width=8, height=8, grid=grid, warps=warps, connections=[], signs=[], name="gate")


class FakeAdapter:
    key = "stub"
    generation = 1
    frame_count = 0
    settle_waits = 0
    settle_timeouts = 0

    def map_name(self, key: Any) -> str:
        return f"M{key[1]}"

    def npcs(self) -> list[Any]:
        return []


def make_agent(tmp_path: Path) -> UniversalAgent:
    kb = KnowledgeBase.empty(tmp_path / "kb.json")
    return UniversalAgent(FakeAdapter(), kb, run_id="t", run_dir=tmp_path / "run",  # type: ignore[arg-type]
                          publish=False, use_brain=False)


def snapshot(badges: int = 1) -> Snapshot:
    screen = ScreenInfo(lines=(), textbox=False, prompt=False, menu=None)
    return Snapshot(frame=0, map=GATE, x=4, y=3, facing="up", mode="overworld", screen=screen, party=(), battle=None,
                    badges=badges, money=0, bag=(), event_flags=0, dex_owned=0)


def gate_world() -> World:
    world = World()
    world.observe(gate_map(), [], 4, 3)
    world.mem(GATE).visits = 1
    world.mem(FOREST).visits = 1
    world.mem(FOREST).warps = {(1, 0): (0, 47)}
    world.mem(ROUTE).visits = 1                             # nothing left to do behind the gate, but the north gate
    return world


def test_route_uses_the_other_door_when_the_preferred_first_hop_is_skipped() -> None:
    world = gate_world()
    world.mem((0, 47)).visits = 1
    first = world.route(GATE)[(0, 47)][1]
    assert first == ("warp", (4, 0))                        # tie: the west door cell is found first
    detour = world.route(GATE, skip={("warp", (4, 0))})
    assert detour[(0, 47)][1] == ("warp", (5, 0)) and detour[FOREST][1] == ("warp", (5, 0))
    # without an alternative the destination is gone (the old behaviour was this for every destination)
    assert (0, 47) not in world.route(GATE, skip={("warp", (4, 0)), ("warp", (5, 0))})


def test_closed_exit_is_closed_also_when_the_route_comes_back_to_the_start_map() -> None:
    world = World()
    for key, warps in {(0, 1): {(5, 5): (0, 41), (9, 9): (0, 45)}, (0, 41): {(3, 7): (0, 1)}}.items():
        world.mem(key).visits = 1
        world.mem(key).warps = dict(warps)
    world.mem((0, 45)).visits = 1
    gym = ("warp", (9, 9))
    assert world.route((0, 1))[(0, 45)][1] == gym
    # the gym door is locked: no detour through the Pokemon Center and back may use it
    assert (0, 45) not in world.route((0, 1), closed={gym})
    assert world.route((0, 1), closed={gym})[(0, 41)][1] == ("warp", (5, 5))


def test_remote_target_takes_the_working_door_when_the_dead_cell_is_blocked(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    info, snap = gate_map(), snapshot()
    agent.world = gate_world()
    agent.came_from = (ROUTE, 0)
    agent.settle_until = 0
    agent.tick = 1000
    agent.world.mem(GATE).blocked[(4, 0)] = agent.tick + 600     # three blocked walks into the dead door cell
    dist, _ = bfs(info, (4, 3), agent.world.blocked_cells(GATE), {(4, 0), (5, 0), (3, 7)})
    assert (4, 0) not in dist and (5, 0) in dist
    found = agent.remote_target(snap, info, dist)
    assert found is not None
    _, target, goal = found
    assert target.via == ("warp", GATE, (5, 0)) and goal == (5, 0)


def test_tabu_exit_is_skipped_without_dropping_the_destination(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    info, snap = gate_map(), snapshot()
    agent.world = gate_world()
    agent.came_from = (ROUTE, 0)
    agent.settle_until = 0
    agent.tick = 1000
    agent.set_tabu(("warp", GATE, (4, 0)), 20_000)
    dist, _ = bfs(info, (4, 3), set(), {(4, 0), (5, 0), (3, 7)})
    found = agent.remote_target(snap, info, dist)
    assert found is not None and found[1].via == ("warp", GATE, (5, 0))


def test_amnesty_lifts_long_tabus_and_failure_counts_but_keeps_short_ones(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.tick = 5000
    long_key, short_key = ("conn", (0, 1), "up"), ("npc", (0, 1), 3)
    agent.set_tabu(long_key, 150_000)
    agent.set_tabu(short_key, AMNESTY_KEEP - 1)
    agent.fail_count[long_key] = 23
    assert agent.amnesty("test") == 1
    assert not agent.is_tabu(long_key) and agent.is_tabu(short_key) and not agent.fail_count
    assert agent.stats["amnesties"] == 1


def test_exit_failure_tabu_is_capped(tmp_path: Path) -> None:
    assert 3000 * 2 ** FAIL_TABU_DOUBLINGS <= 24_000      # 23 failures used to mean 192000 ticks
