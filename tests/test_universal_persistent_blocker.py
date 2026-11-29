"""Universal player: an NPC that never moves after repeated talks across >= 2 visits closes the exit it blocks for the
current badge count. The closure survives amnesty / reloads and the route planner stops choosing destinations that
are only reachable through it (Route 36's Sudowoodo keeps Route 37 shut; the way on is south through Route 32)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ares_u.universal.agent import BLOCKER_GIVEUPS, UNBLOCK_RETALKS, UNBLOCK_TABU, UniversalAgent
from ares_u.universal.knowledge import KnowledgeBase
from ares_u.universal.model import FLOOR, WALL, Connection, MapInfo, Npc, ScreenInfo, Snapshot
from ares_u.universal.world import Target, World, bfs

HUB, TREE, EAST, SOUTH = (3, 29), (3, 30), (3, 31), (3, 40)
START = (1, 8)


def corridor() -> MapInfo:
    """Route 36: a one-wide corridor whose north end (the way to Route 37) is shut by one standing NPC."""
    grid = np.full((9, 3), WALL, dtype=np.int8)
    grid[:, 1] = FLOOR
    return MapInfo(key=TREE, width=3, height=9, grid=grid, warps=[],
                   connections=[Connection(direction="up", dest_map=EAST)], signs=[], name="route36")


def hub() -> MapInfo:
    """Ciudad Malva: Route 36 to the west, Route 32 to the south."""
    grid = np.full((8, 8), FLOOR, dtype=np.int8)
    return MapInfo(key=HUB, width=8, height=8, grid=grid, warps=[],
                   connections=[Connection(direction="left", dest_map=TREE),
                                Connection(direction="down", dest_map=SOUTH)], signs=[], name="malva")


class FakeAdapter:
    key = "stub"
    generation = 2
    frame_count = 0

    def wait(self, frames: int) -> None:
        pass

    def dialog_open(self) -> bool:
        return False

    def in_battle(self) -> bool:
        return False

    def map_name(self, key: Any) -> str:
        return f"M{key[1]}"

    def npcs(self) -> list[Any]:
        return []


def make_agent(tmp_path: Path) -> UniversalAgent:
    kb = KnowledgeBase.empty(tmp_path / "kb.json")
    agent = UniversalAgent(FakeAdapter(), kb, run_id="t", run_dir=tmp_path / "run",  # type: ignore[arg-type]
                           publish=False, use_brain=False)
    world = World()
    for key, conns in {HUB: {"left": TREE, "down": SOUTH}, TREE: {"up": EAST, "right": HUB}, EAST: {}}.items():
        memory = world.mem(key)
        memory.visits = 1
        memory.connections = dict(conns)
    world.mem(SOUTH).visits = 0                              # Route 32: known but never entered
    agent.world = world
    return agent


def give_up(agent: UniversalAgent, info: MapInfo, npcs: list[Npc]) -> None:
    """One visit: the blocker is retalked, awaited and given up on."""
    agent.unreached_keys = {("conn", TREE, "up"): {(1, 0): "up"}}
    dist, _ = bfs(info, START, {(1, 6)}, {(1, 0)})
    target = agent.blocker_target(info, npcs, START, [], dist)
    assert target is not None and isinstance(target, Target) and target.npc == 3
    for _ in range(UNBLOCK_RETALKS):
        assert agent.note_unblock(info, target)
        agent.after_unblock_talk(info, target)
    assert not agent.note_unblock(info, target)               # the wait for scripted movement
    assert agent.note_unblock(info, target)
    agent.after_unblock_talk(info, target)                    # the give-up
    agent.tick += UNBLOCK_TABU + 1


def test_blocker_giving_up_on_two_visits_closes_its_exit_for_this_badge_count(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.cur_badges = 1
    info = corridor()
    npcs = [Npc(index=3, x=1, y=6, sprite=39)]
    exit_key = ("conn", TREE, "up")
    assert BLOCKER_GIVEUPS == 2
    give_up(agent, info, npcs)                                 # first visit: only a story detour is tried
    assert not agent.gates.is_locked(exit_key, 1) and not agent.closed_blocker(TREE, 3)
    assert agent.world.route(HUB, shut=set())[EAST][1] == ("conn", "left")
    give_up(agent, info, npcs)                                 # second visit, nothing moved: shut
    assert agent.gates.is_locked(exit_key, 1) and agent.closed_blocker(TREE, 3)
    assert agent.stats["blocker_closures"] == 1
    # amnesty (stuck level 3 / reload) must not reopen it
    agent.amnesty("atasco nivel 3")
    assert agent.gates.is_locked(exit_key, 1) and agent.closed_blocker(TREE, 3)
    # ...and it is part of what gets pickled with the agent memory
    assert "blockers" in agent.MEMORY_FIELDS and "gates" in agent.MEMORY_FIELDS
    # the next badge opens it again
    agent.cur_badges = 2
    assert not agent.gates.is_locked(exit_key, 2) and not agent.closed_blocker(TREE, 3)


def test_blocker_that_moved_between_visits_does_not_close_anything(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.cur_badges = 1
    info = corridor()
    give_up(agent, info, [Npc(index=3, x=1, y=6, sprite=39)])
    give_up(agent, info, [Npc(index=3, x=1, y=5, sprite=39)])  # it was somewhere else: not the same blocker
    assert not agent.gates.locked and not agent.closed_blocker(TREE, 3)


def test_route_skips_destinations_behind_a_shut_exit() -> None:
    world = World()
    for key, conns in {HUB: {"left": TREE, "down": SOUTH}, TREE: {"up": EAST, "right": HUB}, EAST: {}}.items():
        world.mem(key).visits = 1
        world.mem(key).connections = dict(conns)
    assert EAST in world.route(HUB)
    shut = {("conn", TREE, "up")}
    routes = world.route(HUB, shut=shut)
    assert EAST not in routes                                  # only reachable through the shut exit
    assert routes[TREE][1] == ("conn", "left") and routes[SOUTH][1] == ("conn", "down")


def test_destination_choice_goes_south_once_the_exit_is_shut(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.cur_badges = 1
    agent.came_from = (SOUTH, 0)
    agent.settle_until = 0
    agent.tick = 1000
    agent.world.mem(EAST).npcs = {0: (5, 5, 0, False), 1: (6, 5, 0, False)}   # Route 37: people never talked to
    agent.world.mem(EAST).story = 5.0                          # ...and the story side looks much more attractive
    agent.world.mem(TREE).story = 1.0
    agent.plan = {"dest": EAST, "since": 900, "locked": True}
    info = hub()
    screen = ScreenInfo(lines=(), textbox=False, prompt=False, menu=None)
    snap = Snapshot(frame=0, map=HUB, x=3, y=3, facing="up", mode="overworld", screen=screen, party=(), battle=None,
                    badges=1, money=0, bag=(), event_flags=0, dex_owned=0)
    dist, _ = bfs(info, (3, 3), set(), set(agent.world.crossing_goals(info, "left"))
                  | set(agent.world.crossing_goals(info, "down")))
    open_choice = agent.remote_target(snap, info, dist)
    assert open_choice is not None and open_choice[1].via == ("conn", HUB, "left")   # toward Route 36 / 37
    agent.gates.lock(("conn", TREE, "up"), 1)                                         # the persistent blocker verdict
    shut_choice = agent.remote_target(snap, info, dist)
    assert shut_choice is not None and shut_choice[1].via == ("conn", HUB, "down")    # Route 32 instead
    assert shut_choice[1].key != ("route", EAST)
