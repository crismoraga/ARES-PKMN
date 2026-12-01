"""Universal player: map graph (BFS, routes, learned transitions) and anti-stuck logic, no emulator."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ares_u.universal.agent import PINGPONG_HOPS, UniversalAgent
from ares_u.universal.knowledge import KnowledgeBase
from ares_u.universal.model import FLOOR, LEDGE_DOWN, WALL, WARP_CELL, Connection, MapInfo, Npc, Warp
from ares_u.universal.world import World, bfs, edge_cells, first_step, path_to


def room(width: int = 6, height: int = 5, walls: tuple[tuple[int, int], ...] = ()) -> MapInfo:
    grid = np.full((height, width), FLOOR, dtype=np.int8)
    for x, y in walls:
        grid[y, x] = WALL
    grid[height - 1, 2] = WARP_CELL
    return MapInfo(key=(0, 1), width=width, height=height, grid=grid,
                   warps=[Warp(x=2, y=height - 1, dest_map=(0, 2), dest_index=0)],
                   connections=[Connection(direction="up", dest_map=(0, 3))], signs=[], name="test")


def test_bfs_goes_around_walls_and_ends_on_warp() -> None:
    info = room(walls=((1, 1), (2, 1), (3, 1)))
    dist, parent = bfs(info, (2, 0), set(), {(2, 4)})
    assert (2, 4) in dist
    steps = path_to(parent, (2, 0), (2, 4))
    assert len(steps) == dist[(2, 4)] == 8  # 2 sideways + 4 down + 2 back: detour around the wall row
    assert first_step(parent, (2, 0), (2, 4)) in ("left", "right")


def test_bfs_respects_blocked_cells() -> None:
    info = room(walls=((0, 2), (1, 2), (2, 2), (3, 2), (4, 2)))
    dist, _ = bfs(info, (0, 0), set(), {(2, 4)})
    assert (2, 4) in dist                   # gap at x=5
    dist, _ = bfs(info, (0, 0), {(5, 2)}, {(2, 4)})
    assert (2, 4) not in dist               # an NPC standing in the gap cuts the room


def test_edge_cells_only_open_ones() -> None:
    info = room(walls=((0, 0), (1, 0)))
    assert edge_cells(info, "up") == [(2, 0), (3, 0), (4, 0), (5, 0)]


def test_world_route_through_learned_transitions() -> None:
    world = World()
    world.observe(room(), [], 2, 2)
    world.mem((0, 1)).visits = 1
    world.record_warp((0, 1), (2, 4), (0, 2), (5, 5))
    world.mem((0, 2)).connections["left"] = (0, 4)
    routes = world.route((0, 1))
    assert routes[(0, 2)][1] == ("warp", (2, 4))
    assert routes[(0, 4)][1] == ("warp", (2, 4))       # first hop of a two-map trip
    assert routes[(0, 3)][1] == ("conn", "up")         # connection read from the header
    assert routes[(0, 4)][0] > routes[(0, 2)][0]
    # the crossing that worked is remembered on the far side as the way back
    world.record_connection((0, 1), "up", (0, 3), (2, 9), (2, 0))
    assert world.mem((0, 1)).crossings["up"] == {(2, 0)}
    assert world.mem((0, 3)).crossings["down"] == {(2, 9)}


class StubAdapter:
    key = "stub"
    generation = 1
    frame_count = 0
    settle_waits = 0
    settle_timeouts = 0

    def map_name(self, key: Any) -> str:
        return f"M{key[1]}"


def make_agent(tmp_path: Path) -> UniversalAgent:
    kb = KnowledgeBase.empty(tmp_path / "kb.json")
    return UniversalAgent(StubAdapter(), kb, run_id="t", run_dir=tmp_path / "run",  # type: ignore[arg-type]
                          publish=False, use_brain=False)


def test_pingpong_between_two_maps_is_detected(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    a, b = (0, 0), (0, 12)
    for hop in range(PINGPONG_HOPS):
        agent.tick += 10
        if hop % 2 == 0:
            agent.note_transition(("conn", a, "up"), a, b)
        else:
            agent.note_transition(("conn", b, "down"), b, a)
    assert agent.stats.get("pingpong") == 1
    assert agent.is_tabu(("conn", a, "up")) and agent.is_tabu(("conn", b, "down"))
    assert agent.is_tabu(("route", b))
    assert agent.stuck_events[-1]["kind"] == "pingpong"


def test_no_pingpong_when_progress_or_slow(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    a, b = (0, 0), (0, 12)
    for hop in range(PINGPONG_HOPS):
        agent.tick += 10
        if hop == 3:
            agent.progress_events += 1  # something new happened in between: a real errand
        agent.note_transition(("conn", a if hop % 2 == 0 else b, "x"), a if hop % 2 == 0 else b,
                              b if hop % 2 == 0 else a)
    assert agent.stats.get("pingpong") is None
    slow = make_agent(tmp_path / "slow")
    for hop in range(PINGPONG_HOPS):
        slow.tick += 400  # one hop every 400 ticks is travelling, not oscillating
        slow.note_transition(("warp", a, (1, 1)), a, b)
    assert slow.stats.get("pingpong") is None


def test_story_return_belief_is_optimistic_then_learns(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    assert agent.return_belief() == 0.5
    agent.kb.skills["story_return"] = {"tries": 3, "success": 0}
    assert agent.return_belief() == 0.2
    agent.kb.skills["story_return"] = {"tries": 3, "success": 3}
    assert agent.return_belief() == 0.8


def test_tabu_expires(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.set_tabu(("warp", (0, 1), (2, 4)), 100)
    assert agent.is_tabu(("warp", (0, 1), (2, 4)))
    agent.tick += 101
    assert not agent.is_tabu(("warp", (0, 1), (2, 4)))


def test_standing_npc_stays_blocked_after_it_leaves_the_object_list() -> None:
    """Gen 2 drops far objects: an attendant guarding a door must not make the door look open again."""
    info = room(width=16, height=6)
    world = World()
    guard = Npc(index=3, x=13, y=3, sprite=56)
    world.observe(info, [guard], 7, 4)                         # seen from 6 cells away
    assert world.fogged_npc_cells(info.key, []) == {(13, 3)}   # gone from the list at x=5: still there
    assert world.fogged_npc_cells(info.key, [guard]) == set()  # listed: the live list is used instead
    world.observe(info, [], 5, 4)
    assert world.fogged_npc_cells(info.key, []) == {(13, 3)}
    world.observe(info, [], 10, 4)                             # close enough to see the cell: it left
    assert world.fogged_npc_cells(info.key, []) == set()


def test_wandering_npc_is_not_remembered() -> None:
    info = room(width=16, height=6)
    world = World()
    world.observe(info, [Npc(index=1, x=8, y=2, sprite=7, moving=True)], 2, 2)
    assert world.fogged_npc_cells(info.key, []) == set()


def test_fogged_npc_keeps_the_door_unreachable_for_the_planner() -> None:
    info = room(width=16, height=6)
    world = World()
    world.observe(info, [Npc(index=3, x=13, y=3, sprite=56)], 7, 4)
    blocked = world.fogged_npc_cells(info.key, [])
    near = {(13, 3)}
    dist, _ = bfs(info, (5, 4), set(), {(13, 3)})
    assert (13, 3) in dist
    dist, _ = bfs(info, (5, 4), blocked, near)
    assert (13, 3) not in dist


def ledge_room(sideways: bool) -> MapInfo:
    """Route 30 in miniature: a one-wide corridor (x=3) opens onto a row of hop-down tiles; the only way
    to the exit (top) is to step sideways off the corridor onto the ledge row."""
    grid = np.full((6, 6), WALL, dtype=np.int8)
    grid[3:6, 3] = FLOOR            # corridor from the south
    grid[2, 0:3] = LEDGE_DOWN       # ledge row west of the corridor head
    grid[2, 3] = FLOOR
    grid[0:2, 0:3] = FLOOR          # open ground to the north-west, the exit row is y=0
    return MapInfo(key=(0, 7), width=6, height=6, grid=grid, warps=[], connections=[], signs=[],
                   ledge_sideways=sideways)


def test_gen2_hop_tiles_can_be_walked_sideways() -> None:
    dist, parent = bfs(ledge_room(True), (3, 5), set(), set())
    assert (1, 0) in dist                                   # corridor -> ledge cell -> north
    assert path_to(parent, (3, 5), (2, 1))[:3] == ["up", "up", "up"]
    dist, _ = bfs(ledge_room(False), (3, 5), set(), set())  # Gen 1: ledge tiles are walls but for the hop
    assert (1, 0) not in dist


def test_hop_tile_still_blocks_entry_against_the_hop() -> None:
    grid = np.full((5, 3), FLOOR, dtype=np.int8)
    grid[2, :] = LEDGE_DOWN
    info = MapInfo(key=(0, 8), width=3, height=5, grid=grid, warps=[], connections=[], signs=[],
                   ledge_sideways=True)
    dist, _ = bfs(info, (1, 4), set(), set())
    assert (1, 2) not in dist and (1, 1) not in dist        # from the south the ledge is a wall
    dist, _ = bfs(info, (1, 0), set(), set())
    assert dist.get((1, 3)) == 2                            # from the north it is hopped over


class WalkingStub(StubAdapter):
    def __init__(self, npcs: list[Npc]) -> None:
        self._npcs = npcs

    def npcs(self) -> list[Npc]:
        return self._npcs


def test_fog_ghost_does_not_teach_the_planner_a_wall(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.ad = WalkingStub([])  # type: ignore[assignment]
    snap: Any = type("S", (), {"x": 1, "y": 4})()
    wall = {(x, 2) for x in range(8)}
    goals: Any = {(x, 0): "up" for x in range(8)}
    # a real wall across the room: unreachable, the failure is learned
    walled = room(width=8, height=6, walls=tuple(wall))
    assert agent.fog_only_block(walled, snap, goals) is False
    # only an NPC (live, in the object list) in a one-cell gap: also not fog-only
    gap = room(width=8, height=6, walls=tuple(c for c in wall if c != (4, 2)))
    agent.ad = WalkingStub([Npc(index=1, x=4, y=2, sprite=1)])  # type: ignore[assignment]
    assert agent.fog_only_block(gap, snap, goals) is False
    # the NPC is gone from the object list (ghost only in the fog memory): the way is open
    agent.ad = WalkingStub([])  # type: ignore[assignment]
    assert agent.fog_only_block(gap, snap, goals) is True


def test_pp_restore_counts_as_a_heal() -> None:
    from ares_u.universal.agent import pp_restored
    from ares_u.universal.model import MonInfo, MoveInfo

    def mon(pp: int) -> MonInfo:
        move = MoveInfo(move_id=33, name="Placaje", type="normal", power=35, accuracy=95, pp=pp, max_pp=35)
        return MonInfo(species_id=1, national_dex=1, name="X", level=5, hp=20, max_hp=20, types=("normal",),
                       status="", moves=(move,))

    assert pp_restored((mon(2),), (mon(35),))
    assert not pp_restored((mon(30),), (mon(35),))
    assert not pp_restored((mon(2),), (mon(2),))


def test_successful_door_resets_its_push_counters(tmp_path: Path) -> None:
    class Door(StubAdapter):
        def invalidate(self) -> None:
            pass

    agent = make_agent(tmp_path)
    agent.ad = Door()  # type: ignore[assignment]
    src, dst = (26, 5), (26, 3)
    info = room(width=10, height=8)
    world_mem = agent.world.observe(info, [], 3, 6)
    world_mem.key = src
    agent.world.maps[src] = agent.world.maps.pop((0, 1))
    agent.world.maps[src].warps = {(3, 7): dst}
    door = ("warp", src, (3, 7))
    other = ("warp", src, (0, 7))
    agent.push_tries.update({door: 13, other: 9})
    agent.fail_count.update({door: 2, other: 2})
    agent.tick += 1
    agent.last_walk = (src, (3, 6), "down", agent.tick - 1)
    prev: Any = type("S", (), {"map": src, "x": 3, "y": 6})()
    snap: Any = type("S", (), {"map": dst, "x": 5, "y": 5})()
    agent.on_map_change(prev, snap)
    assert door not in agent.push_tries and door not in agent.fail_count
    assert agent.push_tries[other] == 9 and agent.fail_count[other] == 2   # other doors keep their record


def test_trainer_walking_through_a_corridor_leaves_no_ghosts() -> None:
    info = room(width=8, height=8)
    world = World()
    for y in (5, 4, 3):  # a 'standing' trainer walks down toward the player: new cell every look
        world.observe(info, [Npc(index=3, x=5, y=y, sprite=39)], 5, 7)
    assert world.fogged_npc_cells(info.key, []) == set()
    world.observe(info, [Npc(index=3, x=5, y=3, sprite=39)], 5, 7)   # it stopped: now it is an obstacle
    assert world.fogged_npc_cells(info.key, []) == {(5, 3)}


def test_fogged_npc_is_forgotten_after_its_ttl() -> None:
    from ares_u.universal.world import FOG_TTL

    info = room(width=16, height=6)
    world = World()
    world.tick = 10
    world.observe(info, [Npc(index=3, x=13, y=3, sprite=56)], 7, 4)
    world.tick = 10 + FOG_TTL
    assert world.fogged_npc_cells(info.key, []) == {(13, 3)}
    world.tick = 11 + FOG_TTL
    assert world.fogged_npc_cells(info.key, []) == set()


def test_gate_lock_ignores_exits_that_were_already_crossed(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.world.mem((26, 3)).connections_used["up"] = (26, 1)
    agent.world.mem((26, 3)).warps_used[(3, 3)] = (26, 4)
    for key in (("conn", (26, 3), "up"), ("warp", (26, 3), (3, 3))):
        for _ in range(4):
            agent.gate_lock(key, 0)
        assert not agent.gates.is_locked(key, 0)
    fresh = ("conn", (26, 3), "right")   # never crossed: a real guard locks it on the second push-back
    agent.gate_lock(fresh, 0)
    agent.gate_lock(fresh, 0)
    assert agent.gates.is_locked(fresh, 0)


def test_pacing_npc_is_a_wanderer_but_a_trainer_that_walked_once_is_not() -> None:
    info = room(width=8, height=8)
    world = World()
    for x in (2, 3, 2, 3):                       # paces back and forth
        world.observe(info, [Npc(index=1, x=x, y=4, sprite=39), Npc(index=2, x=6, y=1 + (x > 2), sprite=39)],
                      5, 7)
    assert world.wanderers(info.key) == {1, 2}
    world2 = World()
    for y in (2, 3, 4, 4, 4):                    # walks up to the player once, then stands
        world2.observe(info, [Npc(index=3, x=5, y=y, sprite=39)], 5, 7)
    assert world2.wanderers(info.key) == {3}     # two steps counted: planning treats it as passable...
    assert world2.fogged_npc_cells(info.key, []) == {(5, 4)}  # ...but its resting cell is remembered


def test_link_blocked_survives_one_lucky_success() -> None:
    world = World()
    via = ("warp", (5, 0))
    for _ in range(40):
        world.note_link((20, 1), "warp:26.5", via, False)
    assert world.link_blocked((20, 1), "warp:26.5", via)
    world.note_link((20, 1), "warp:26.5", via, True)
    assert world.link_blocked((20, 1), "warp:26.5", via)     # 1 success vs 40 failures: still dead
    for _ in range(10):
        world.note_link((20, 1), "warp:26.5", via, True)
    assert not world.link_blocked((20, 1), "warp:26.5", via)  # genuinely flickering: stay in the plan
