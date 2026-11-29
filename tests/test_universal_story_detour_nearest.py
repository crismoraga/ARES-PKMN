"""Universal player: a story detour looks for the scene in the NEAREST maps with work left (NPCs never talked to,
doors never tried) before it goes back to the place of the last story gain.

Cristal, 1 badge, run cristal-fix8: Azalea Town's well is shut by a Rocket who only steps aside after Kurt's scene
(his house is one door away) and the gym door by another standing NPC. The detour after the give-up always chose
Gimnasio Malva (the map with the most story weight, a whole trip back through Union Cave) while Kurt's house and the
other houses had NPCs nobody had talked to; the second give-up then closed the well's warp until the next badge, so
the Slowpoke Well was never entered. A cave behind a town must not be written off as a dead end either before the
agent has walked into it."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ares_u.universal.agent import (BLOCKER_GIVEUPS, DEAD_ENTRIES, DEAD_MIN_CELLS, DETOUR_SWEEP_MAX, UNBLOCK_RETALKS,
                                    UNBLOCK_TABU, UniversalAgent)
from ares_u.universal.knowledge import KnowledgeBase
from ares_u.universal.model import FLOOR, WALL, MapInfo, Npc, ScreenInfo, Snapshot
from ares_u.universal.world import Target, World, bfs

AZALEA, ROUTE33, PC, KURT, MART, GYM, WELL = (8, 7), (8, 6), (8, 1), (8, 4), (8, 3), (8, 5), (3, 40)
VIOLET, VIOLET_GYM, UNION = (10, 5), (10, 7), (3, 37)
WELL_DOOR, KURT_DOOR, PC_DOOR, MART_DOOR, GYM_DOOR = (31, 7), (9, 5), (15, 9), (21, 5), (10, 15)
NAMES = {AZALEA: "Azalea", KURT: "Casa de Kurt", PC: "Centro Pokemon Azalea", MART: "Tienda", WELL: "Pozo Slowpoke",
         VIOLET_GYM: "Gimnasio Malva", UNION: "Cueva Union"}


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
        return NAMES.get(key, f"Mapa {key[0]}.{key[1]}")

    def npcs(self) -> list[Any]:
        return []


def town() -> MapInfo:
    grid = np.full((12, 40), FLOOR, dtype=np.int8)
    return MapInfo(key=AZALEA, width=40, height=12, grid=grid, warps=[], connections=[], signs=[], name="azalea")


def make_agent(tmp_path: Path, *, talked_pc: bool = True) -> UniversalAgent:
    kb = KnowledgeBase.empty(tmp_path / "kb.json")
    agent = UniversalAgent(FakeAdapter(), kb, run_id="t", run_dir=tmp_path / "run",  # type: ignore[arg-type]
                           publish=False, use_brain=False)
    world = World()
    layout: dict[Any, dict[Any, Any]] = {
        AZALEA: {PC_DOOR: PC, KURT_DOOR: KURT, MART_DOOR: MART, GYM_DOOR: GYM, WELL_DOOR: WELL},
        PC: {(3, 7): AZALEA}, KURT: {(3, 7): AZALEA}, MART: {(3, 7): AZALEA},
        ROUTE33: {(11, 9): UNION}, UNION: {(17, 31): ROUTE33, (5, 19): VIOLET},
        VIOLET: {(18, 17): VIOLET_GYM, (9, 17): PC}, VIOLET_GYM: {(4, 15): VIOLET},
    }
    for key, warps in layout.items():
        memory = world.mem(key)
        memory.visits = 3
        memory.visited = {(x, 1) for x in range(30)}
        memory.walkable = 60
        memory.warps = dict(warps)
        memory.warps_used = {c: d for c, d in warps.items() if d not in (WELL, GYM)}
    world.mem(AZALEA).connections = {"right": ROUTE33}
    world.mem(ROUTE33).connections = {"left": AZALEA}
    world.mem(WELL).visits = 0                                 # the Slowpoke Well: known, never entered
    world.mem(GYM).visits = 0
    world.mem(VIOLET_GYM).story = 12.0                          # the last badge: the highest story weight
    # who is inside: the PC was talked to long ago, Kurt's house and the mart have NPCs nobody talked to
    world.mem(PC).npcs = {2: (9, 6, 64, False)}
    world.mem(PC).talked = {2: 5} if talked_pc else {}
    world.mem(KURT).npcs = {1: (3, 2, 11, False), 2: (5, 3, 38, False)}
    world.mem(MART).npcs = {1: (1, 3, 57, False)}
    agent.world = world
    agent.ad = FakeAdapter()  # type: ignore[assignment]
    agent.cur_badges = 1
    return agent


def snapshot(key: Any) -> Snapshot:
    screen = ScreenInfo(lines=(), textbox=False, prompt=False, menu=None)
    return Snapshot(frame=0, map=key, x=3, y=7, facing="up", mode="overworld", screen=screen, party=(),
                    battle=None, badges=1, money=0, bag=(), event_flags=0, dex_owned=0)


def here() -> Any:
    return town()


# ------------------------------------------------------------------------------------------ nearest map first
def test_detour_prefers_the_nearest_map_with_untalked_npcs_over_the_gym_with_the_most_story(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.story_detour(here())
    assert agent.detour is not None
    assert agent.detour["dest"] in (KURT, MART)                # one door away, NPCs nobody talked to
    assert agent.detour["dest"] != VIOLET_GYM                  # not the far gym of the last badge
    assert agent.detour["gate_map"] == AZALEA and agent.detour["sweep"]
    assert agent.plan is not None and agent.plan["dest"] == agent.detour["dest"] and agent.plan["locked"]


def test_more_work_wins_among_equally_near_maps(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.story_detour(here())
    assert agent.detour is not None and agent.detour["dest"] == KURT   # two untalked NPCs against the mart's one


def test_maps_already_talked_to_are_not_candidates(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    assert agent.map_work(PC) == 0.0                           # its only NPC was talked to
    assert agent.map_work(KURT) == 2.0 and agent.map_work(MART) == 1.0
    agent.world.mem(KURT).talked = {1: 7, 2: 7}
    agent.world.mem(MART).talked = {1: 7}
    assert agent.nearest_story_work(AZALEA) is None or agent.nearest_story_work(AZALEA) != PC


def test_unvisited_houses_count_as_work_but_not_the_door_the_rocket_blocks(tmp_path: Path) -> None:
    """Azalea's other houses were never entered: they are work. The well (its door is the unreached one) is not."""
    agent = make_agent(tmp_path)
    for key in (KURT, MART):
        agent.world.mem(key).talked = {i: 7 for i in agent.world.mem(key).npcs}
    agent.world.mem(MART).visits = 0                           # never entered
    agent.world.mem(GYM).visits = 1                            # (not a candidate in this test)
    agent.unreached_keys = {("warp", AZALEA, WELL_DOOR): {(31, 7): None}}
    assert agent.nearest_story_work(AZALEA, radius=75.0) == MART
    agent.world.mem(MART).visits = 1
    agent.world.mem(AZALEA).warps_used[MART_DOOR] = MART
    assert agent.nearest_story_work(AZALEA, radius=75.0) is None   # the well is behind the Rocket, nothing else near
    agent.unreached_keys = {}
    assert agent.nearest_story_work(AZALEA, radius=75.0) == WELL


def test_radius_keeps_the_sweep_around_the_blocked_map(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    for key in (KURT, MART, PC):
        agent.world.mem(key).talked = {i: 7 for i in agent.world.mem(key).npcs}
    agent.world.mem(WELL).visits = agent.world.mem(GYM).visits = 1
    agent.world.mem(VIOLET).npcs = {1: (1, 3, 40, False)}      # work, but 3 hops away
    assert agent.nearest_story_work(AZALEA) == VIOLET
    assert agent.nearest_story_work(AZALEA, radius=50.0) is None


def test_nearer_by_route_cost_beats_more_work_farther_away(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.world.mem(VIOLET).npcs = {i: (i, 3, 40, False) for i in range(8)}   # lots of work, three hops away
    assert agent.nearest_story_work(AZALEA) == KURT


def test_without_nearby_work_the_detour_goes_where_the_story_last_advanced(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    for key in (KURT, MART):
        agent.world.mem(key).talked = {i: 7 for i in agent.world.mem(key).npcs}
    # the well and gym doors are known but locked / used: nothing left in town
    agent.world.mem(AZALEA).warps_used.update({WELL_DOOR: WELL, GYM_DOOR: GYM})
    agent.world.mem(WELL).visits = agent.world.mem(GYM).visits = 1
    agent.story_detour(here())
    assert agent.detour is not None and agent.detour["dest"] == VIOLET_GYM and not agent.detour.get("sweep")


# ------------------------------------------------------------------------------------------ the sweep
def test_sweep_continues_with_the_next_nearest_map_until_a_story_gain(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.story_detour(here())
    assert agent.detour is not None and agent.detour["dest"] == KURT
    agent.update_detour(snapshot(KURT))                        # arrived: everybody is talkable again
    assert agent.detour is not None and agent.detour["arrived"] and not agent.world.mem(KURT).talked
    agent.update_detour(snapshot(AZALEA))                      # left Kurt's house, nothing happened
    assert agent.detour is not None and agent.detour["dest"] == MART and agent.detour["swept"] == [KURT]
    assert agent.detour["gate_map"] == AZALEA and not agent.detour["arrived"]
    agent.update_detour(snapshot(MART))
    agent.update_detour(snapshot(AZALEA))                      # nothing left to sweep (the PC was talked to)
    assert agent.detour is None or agent.detour["dest"] not in (KURT, MART)


def test_sweep_is_bounded(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    assert DETOUR_SWEEP_MAX >= 2
    detour = {"dest": MART, "gate_map": AZALEA, "swept": [(0, i) for i in range(DETOUR_SWEEP_MAX)], "sweep": True}
    agent.continue_sweep(detour, AZALEA)
    assert agent.detour is None


def test_story_gain_ends_the_sweep_and_reopens_the_closed_well(tmp_path: Path) -> None:
    """Kurt's scene (an event flag) lets the Rocket go: the well's warp is open again, the sweep is over."""
    agent = make_agent(tmp_path)
    agent.blockers[(AZALEA, 1)] = {"badges": 1, "pos": (31, 9), "giveups": BLOCKER_GIVEUPS,
                                   "closed": [("warp", AZALEA, WELL_DOOR)]}
    agent.gates.lock(("warp", AZALEA, WELL_DOOR), 1)
    assert agent.closed_blocker(AZALEA, 1) and agent.gates.is_locked(("warp", AZALEA, WELL_DOOR), 1)
    agent.set_tabu(("unblock", AZALEA, 1), UNBLOCK_TABU)
    agent.start_detour(KURT, "test", gate_map=AZALEA, sweep=True)
    agent.gain("event", 1, snapshot(KURT), "Evento de historia")
    assert not agent.gates.is_locked(("warp", AZALEA, WELL_DOOR), 1)
    assert not agent.closed_blocker(AZALEA, 1) and not agent.is_tabu(("unblock", AZALEA, 1))
    assert agent.detour is not None and agent.detour["gate_map"] is None and not agent.detour["sweep"]
    agent.update_detour(snapshot(KURT))
    agent.update_detour(snapshot(AZALEA))                      # leaving the house ends the detour, no further sweep
    assert agent.detour is None


def test_a_blocker_closure_reopens_at_most_twice(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    for n in range(3):
        agent.blockers[(AZALEA, 1)] = {**agent.blockers.get((AZALEA, 1), {"badges": 1, "pos": (31, 9)}),
                                       "giveups": BLOCKER_GIVEUPS, "closed": [("warp", AZALEA, WELL_DOOR)]}
        agent.gates.lock(("warp", AZALEA, WELL_DOOR), 1)
        agent.unlock_scene(AZALEA)
        assert agent.gates.is_locked(("warp", AZALEA, WELL_DOOR), 1) == (n >= 2)


def corridor_blocker(agent: UniversalAgent) -> tuple[MapInfo, list[Npc], Target]:
    """Azalea's east end: a one-wide street to the well door, a Rocket standing in it."""
    grid = np.full((9, 3), WALL, dtype=np.int8)
    grid[:, 1] = FLOOR
    info = MapInfo(key=AZALEA, width=3, height=9, grid=grid, warps=[], connections=[], signs=[], name="azalea")
    npcs = [Npc(index=1, x=1, y=6, sprite=39)]
    agent.unreached_keys = {("warp", AZALEA, WELL_DOOR): {(1, 0): None}}
    dist, _ = bfs(info, (1, 8), {(1, 6)}, {(1, 0)})
    target = agent.blocker_target(info, npcs, (1, 8), [], dist)
    assert target is not None and target.npc == 1
    return info, npcs, target


def test_first_giveup_on_the_rocket_starts_a_sweep_of_azaleas_houses_not_a_trip_to_violet(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    info, _, target = corridor_blocker(agent)
    for _ in range(UNBLOCK_RETALKS):
        assert agent.note_unblock(info, target)
        agent.after_unblock_talk(info, target)
    assert not agent.note_unblock(info, target)               # the wait for scripted movement
    assert agent.note_unblock(info, target)
    agent.after_unblock_talk(info, target)                     # the give-up
    assert agent.detour is not None and agent.detour["dest"] in (KURT, MART)
    assert agent.detour["dest"] != VIOLET_GYM


# ------------------------------------------------------------------------------------------ dead ends
def test_a_cave_entered_only_at_its_door_is_never_a_dead_end(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    cave = (3, 41)
    agent.world.mem(cave).visits = 3
    agent.world.mem(cave).visited = {(1, 1), (1, 2), (2, 2)}  # in and straight out again
    agent.world.mem(cave).walkable = 200
    for i in range(DEAD_ENTRIES):
        agent.note_window_entry((cave, KURT)[i % 2])
    agent.mark_dead({cave}, "test")
    assert not agent.dead_active(cave) and cave not in agent.dead_maps


def test_a_cave_walked_far_in_can_still_be_a_dead_end(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    cave = (3, 41)
    agent.world.mem(cave).visits = 9
    agent.world.mem(cave).visited = {(x, 1) for x in range(DEAD_MIN_CELLS + 3)}
    agent.world.mem(cave).walkable = 200
    agent.mark_dead({cave}, "test")
    assert agent.dead_active(cave)


# ------------------------------------------------------------------------------------------ npc-walled exits
def test_an_exit_walled_off_by_a_standing_npc_is_shut_for_every_route_for_a_while(tmp_path: Path) -> None:
    """Azalea's gym door behind its keeper: each house door used to offer a 'fresh entry' to try it again (the
    'Viajar a Mapa 8.5' loop through the Pokemon Center, the mart, Kurt's house...)."""
    from ares_u.universal.agent import NPC_SHUT_TICKS
    from ares_u.universal.model import WARP_CELL, Warp
    agent = make_agent(tmp_path)
    agent.came_from = (ROUTE33, 0)
    grid = np.full((9, 3), WALL, dtype=np.int8)
    grid[:, 1] = FLOOR
    grid[0, 1] = WARP_CELL
    info = MapInfo(key=AZALEA, width=3, height=9, grid=grid, warps=[Warp(x=1, y=0, dest_map=GYM, dest_index=0)],
                   connections=[], signs=[], name="azalea")
    agent.world.mem(AZALEA).warps = {(1, 0): GYM}
    agent.world.mem(AZALEA).warps_used = {}
    snap = replace(snapshot(AZALEA), x=1, y=8)
    keeper = [Npc(index=1, x=1, y=6, sprite=39)]
    agent.ad.npcs = lambda: keeper  # type: ignore[method-assign]
    dist, _ = bfs(info, (1, 8), {(1, 6)}, {(1, 0)})            # the keeper stands at (1, 6)
    assert (1, 0) not in dist
    agent.unusable_exits(snap, info, dist, None, True)
    door = ("warp", AZALEA, (1, 0))
    assert door in agent.npc_shut and door in agent.shut_exits(1)
    assert GYM not in agent.world.route(PC, shut=agent.shut_exits(1))     # not even through another entry
    assert GYM in agent.world.route(PC)
    agent.tick += NPC_SHUT_TICKS + 1                           # the keeper may have moved: planned again
    assert door not in agent.shut_exits(1)
    agent.npc_shut[door] = agent.tick
    keeper.clear()
    dist, _ = bfs(info, (1, 8), set(), {(1, 0)})               # keeper gone: reachable, the shut is lifted
    agent.unusable_exits(snap, info, dist, None, True)
    assert door not in agent.npc_shut
