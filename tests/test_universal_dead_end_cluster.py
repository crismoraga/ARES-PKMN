"""Universal player: a dead-end cluster (Ruinas de Alfa: a courtyard with Unown puzzle chambers) must stop being
valued once the agent has entered it over and over without learning anything.

Cristal, 1 badge, run cristal-fix6: Mapa 3.22 (the courtyard) was entered 389 times, hub-and-spoke between 3.27, 3.28,
3.24 and the gate houses, so the pair ping-pong detector never fired; 'new_map' targets of the unreachable chambers
(value 1.0, never entered = 'newest region') outbid Route 32's real exits for 400k frames, and every stuck level 3
amnesty lifted the tabus that had just been earned."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ares_u.universal.agent import (DEAD_ENTRIES, DEAD_MIN_VISITS, DEAD_STALLS, PINGPONG_HOPS, UniversalAgent)
from ares_u.universal.knowledge import KnowledgeBase
from ares_u.universal.model import FLOOR, WARP_CELL, MapInfo, ScreenInfo, Snapshot, Warp
from ares_u.universal.world import World

ROUTE, GATE, COURT, CHAMBER, HALL, UNSEEN = (10, 1), (10, 12), (3, 22), (3, 27), (3, 28), (3, 23)
START = (4, 3)


class FakeAdapter:
    key = "stub"
    generation = 2
    frame_count = 0
    settle_waits = 0
    settle_timeouts = 0

    def map_name(self, key: Any) -> str:
        return f"M{key[0]}.{key[1]}"

    def npcs(self) -> list[Any]:
        return []

    def load_state(self, state: bytes) -> None:
        pass


def make_agent(tmp_path: Path) -> UniversalAgent:
    kb = KnowledgeBase.empty(tmp_path / "kb.json")
    agent = UniversalAgent(FakeAdapter(), kb, run_id="t", run_dir=tmp_path / "run",  # type: ignore[arg-type]
                           publish=False, use_brain=False)
    world = World()
    layout: dict[Any, dict[tuple[int, int], Any]] = {
        ROUTE: {(4, 2): GATE, (11, 73): None},               # Route 32: the gate to the ruins and the real way on
        GATE: {(0, 4): COURT, (9, 4): ROUTE},
        COURT: {(2, 17): UNSEEN, (10, 13): CHAMBER, (17, 11): HALL, (13, 20): GATE},
        CHAMBER: {(10, 13): COURT, (3, 15): UNSEEN},
        HALL: {(2, 7): COURT},
    }
    for key, warps in layout.items():
        memory = world.mem(key)
        memory.visits = 1
        memory.visited = {(x, 1) for x in range(20)}      # walked deep enough to be judged
        memory.walkable = 100
        memory.warps = dict(warps)
        memory.warps_used = {cell: dest for cell, dest in warps.items() if dest is not None and dest != UNSEEN}
    world.mem(ROUTE).warps[(11, 73)] = (10, 13)              # Route 32's Pokemon Center: a known, never entered map
    world.mem((10, 13)).visits = 0
    world.mem(UNSEEN).visits = 0
    agent.world = world
    agent.cur_badges = 1
    agent.came_from = (ROUTE, 0)
    return agent


def snapshot(key: Any = COURT, badges: int = 1) -> Snapshot:
    screen = ScreenInfo(lines=(), textbox=False, prompt=False, menu=None)
    return Snapshot(frame=0, map=key, x=START[0], y=START[1], facing="up", mode="overworld", screen=screen, party=(),
                    battle=None, badges=badges, money=0, bag=(), event_flags=0, dex_owned=0)


def court_info() -> MapInfo:
    grid = np.full((8, 8), FLOOR, dtype=np.int8)
    grid[0, 2] = grid[0, 5] = WARP_CELL
    warps = [Warp(x=2, y=0, dest_map=UNSEEN, dest_index=0), Warp(x=5, y=0, dest_map=GATE, dest_index=0)]
    return MapInfo(key=COURT, width=8, height=8, grid=grid, warps=warps, connections=[], signs=[], name="court")


def enter_hub_and_spokes(agent: UniversalAgent, entries: int) -> None:
    """The courtyard is the hub: every second entry is the courtyard, the others its spokes."""
    spokes = [CHAMBER, COURT, HALL, COURT, GATE, COURT]
    for i in range(entries):
        agent.note_window_entry(spokes[i % len(spokes)])


def test_hub_and_spoke_cycle_is_a_ping_pong() -> None:
    """A<->B alternation was the only cycle detected; a hub with two spokes (A->B->A->C->A->B) never was."""
    agent = UniversalAgent(FakeAdapter(), KnowledgeBase.empty(Path("kb-unused.json")),  # type: ignore[arg-type]
                           run_id="t", run_dir=Path("run-unused"), publish=False, use_brain=False)
    hops = [(COURT, CHAMBER), (CHAMBER, COURT), (COURT, HALL), (HALL, COURT), (COURT, CHAMBER), (CHAMBER, COURT)]
    assert PINGPONG_HOPS == len(hops)
    for i, (src, dest) in enumerate(hops):
        agent.tick = 100 + 10 * i
        agent.note_transition(("warp", src, (1, 1)), src, dest)
    assert agent.stats.get("pingpong") == 1
    assert agent.stuck_events and agent.stuck_events[-1]["kind"] == "pingpong"


def test_many_entries_without_a_gain_make_the_cluster_dead(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    enter_hub_and_spokes(agent, DEAD_ENTRIES - 1)
    assert not agent.dead_maps                               # not yet
    agent.note_window_entry(COURT)
    assert {COURT, CHAMBER, HALL, GATE} <= set(agent.dead_maps)
    assert ROUTE not in agent.dead_maps                      # Route 32 was never part of the window
    assert agent.stats["dead_ends"] == 1
    assert "dead_maps" in agent.MEMORY_FIELDS                # survives a --resume


def test_dead_cluster_frontier_is_worth_nothing(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    parents_of = {UNSEEN: [COURT, CHAMBER], (10, 13): [ROUTE]}
    agent.refresh_dead(parents_of)
    assert agent.map_pending_value(UNSEEN, False, False) == 1.0   # before: a brand new map worth 'new_map'
    enter_hub_and_spokes(agent, DEAD_ENTRIES)
    agent.refresh_dead(parents_of)
    assert agent.map_pending_value(UNSEEN, False, False) == 0.0   # only reachable through the dead end
    assert agent.map_pending_value((10, 13), False, False) > 0     # Route 32's Pokemon Center is not
    # local targets: the courtyard's doors are no longer offered, in the live map they still are
    info = court_info()
    snap = snapshot(COURT)
    agent.world.observe(info, [], 4, 3)
    assert not [t for t in agent.local_targets(snap, info, []) if t.key[0] in ("warp", "coverage")]
    agent.dead_maps.clear()
    assert [t for t in agent.local_targets(snap, info, []) if t.key[0] == "warp"]


def test_remote_target_leaves_the_cluster_for_the_live_exit(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent.tick = 5000
    agent.settle_until = 0
    agent.entry = None
    agent.world.mem(ROUTE).visited = set()                   # Route 32 is almost unexplored: coverage 0.2
    agent.world.mem(ROUTE).walkable = 100
    info = court_info()
    snap = snapshot(COURT)
    agent.world.observe(info, [], 4, 3)
    agent.world.mem(COURT).warps_used = {(5, 0): GATE}
    goals = {c for c in ((2, 0), (5, 0))}
    from ares_u.universal.world import bfs
    dist, _ = bfs(info, START, set(), goals)
    before = agent.remote_target(snap, info, dist)
    assert before is not None and before[1].key[1] in (UNSEEN, CHAMBER, HALL, GATE, ROUTE)
    agent.mark_dead({COURT, CHAMBER, HALL, GATE}, "test")
    after = agent.remote_target(snap, info, dist)
    assert after is not None and after[1].key[1] not in (UNSEEN, CHAMBER, HALL)


def test_a_new_transition_or_story_gain_resets_the_window(tmp_path: Path) -> None:
    """Mt. Moon: lots of re-entries, but every ladder used for the first time is learning, not a dead end."""
    agent = make_agent(tmp_path)
    for i in range(3 * DEAD_ENTRIES):
        agent.note_window_entry((CHAMBER, COURT)[i % 2])
        if i % (DEAD_ENTRIES // 2) == 0:
            agent.world.mem(COURT).warps_used[(30 + i, 30)] = CHAMBER   # a ladder used for the first time
    assert not agent.dead_maps
    agent.strong_events += 1                                 # an event / new map / item
    for i in range(DEAD_ENTRIES - 1):
        agent.note_window_entry((CHAMBER, COURT)[i % 2])
    agent.strong_events += 1
    for i in range(DEAD_ENTRIES - 1):
        agent.note_window_entry((CHAMBER, COURT)[i % 2])
    assert not agent.dead_maps


def test_journey_over_many_maps_is_not_a_cluster(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    for i in range(DEAD_ENTRIES + 5):
        agent.note_window_entry((i // 3, i))                 # a different map each time: nothing repeats
    assert not agent.dead_maps
    assert DEAD_MIN_VISITS >= 2


def test_dead_end_expires_with_the_next_badge_and_not_with_amnesty(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    enter_hub_and_spokes(agent, DEAD_ENTRIES)
    assert agent.dead_active(CHAMBER)
    agent.tick = 10_000
    agent.set_tabu(("route", CHAMBER), 20_000)
    agent.amnesty("atasco nivel 3")                          # lifts tabus...
    assert agent.dead_active(CHAMBER)                        # ...but a dead end stays dead
    agent.cur_badges = 2
    assert not agent.dead_active(CHAMBER)                    # a new badge opens the world up again


def test_exempt_maps_stay_alive(tmp_path: Path) -> None:
    """The gym goal, a story detour and a quest-item errand outrank the dead-end verdict."""
    agent = make_agent(tmp_path)
    agent.mark_dead({COURT, CHAMBER}, "test")
    assert agent.dead_active(COURT)
    agent.gym_goal = COURT
    assert not agent.dead_active(COURT) and agent.dead_active(CHAMBER)
    agent.gym_goal = None
    agent.detour = {"dest": CHAMBER, "since": 0, "arrived": False}
    assert not agent.dead_active(CHAMBER)


def test_stuck_level_3_twice_in_one_map_without_a_gain_closes_it(tmp_path: Path) -> None:
    """A silent spell inside one chamber: the reload + amnesty at stuck level 3 used to be the only reaction."""
    agent = make_agent(tmp_path)
    info = court_info()
    snap = snapshot(CHAMBER)
    for episode in range(DEAD_STALLS):
        assert not agent.dead_active(CHAMBER) or episode == DEAD_STALLS
        agent.tick += 5000
        agent.progress_tick = agent.weak_tick = agent.tick - 2600   # stall > 2500 ticks: level 3
        agent.stuck_level = 0
        assert agent.anti_stuck(snap, info)
    assert agent.dead_active(CHAMBER)
    # a story gain in between starts the count again
    other = make_agent(tmp_path)
    for episode in range(DEAD_STALLS):
        other.strong_events += 1
        other.tick += 5000
        other.progress_tick = other.weak_tick = other.tick - 2600
        other.stuck_level = 0
        assert other.anti_stuck(snap, info)
    assert not other.dead_active(CHAMBER)


def test_open_world_maps_are_never_part_of_the_cluster(tmp_path: Path) -> None:
    """Route 32 is entered often too (the way into the ruins) but has edge connections and a frontier of its own."""
    agent = make_agent(tmp_path)
    agent.world.mem(ROUTE).connections = {"up": (10, 5), "down": (8, 6)}
    spokes = [CHAMBER, COURT, ROUTE, COURT, GATE, COURT, ROUTE, HALL]
    for i in range(DEAD_ENTRIES):
        agent.note_window_entry(spokes[i % len(spokes)])
    assert ROUTE not in agent.dead_maps and COURT in agent.dead_maps


NAMES = {ROUTE: "Ruta 32", GATE: "Puerta Ruinas Alfa", COURT: "Mapa 3.22", (10, 10): "Centro Pokemon Malva",
         (26, 5): "Centro Pokemon Cerezo", (10, 7): "Gimnasio Malva", (10, 5): "Ciudad Malva"}


class NamedAdapter(FakeAdapter):
    def map_name(self, key: Any) -> str:
        return NAMES.get(key, f"Mapa {key[0]}.{key[1]}")


def named_agent(tmp_path: Path) -> UniversalAgent:
    agent = make_agent(tmp_path)
    agent.ad = NamedAdapter()  # type: ignore[assignment]
    for key, conns in {(10, 10): {(3, 7): (10, 5)}, (26, 5): {(3, 7): (26, 3)}, (10, 7): {(4, 15): (10, 5)},
                       (10, 5): {(9, 17): (10, 10), (18, 17): (10, 7)}}.items():
        memory = agent.world.mem(key)
        memory.visits = 1
        memory.warps = dict(conns)
    agent.world.mem(ROUTE).connections = {"up": (10, 5)}
    agent.world.mem((10, 5)).connections = {"down": ROUTE}
    agent.world.mem((26, 3)).visits = 1
    return agent


def say(agent: UniversalAgent, *lines: str) -> None:
    agent.recent_lines.clear()
    agent.recent_lines.extend(lines)


def test_pushback_dialog_naming_a_place_starts_a_detour_there(tmp_path: Path) -> None:
    """Route 32 (Cristal): 'Un tipo con gafas te buscaba. Te esta esperando en el CENTRO POKEMON' pushes the player back
    every time; it is a scene, and the story goes on at the (nearest) Pokemon Center."""
    agent = named_agent(tmp_path)
    say(agent, "'Espera! 'Por que corres?", "Un tipo con gafas", "te buscaba.", "Compruebalo. Te", "esta esperando en", "el CENTRO POKEMON.")
    assert agent.hinted_map(ROUTE) == (10, 10)               # Malva's, not Cerezo's (farther) and not the gym
    agent.gate_lock(("warp", ROUTE, (11, 73)), 1)            # first push-back: no lock yet, but the hint is followed
    assert agent.detour is not None and agent.detour["dest"] == (10, 10) and agent.detour["gate_map"] == ROUTE
    assert not agent.gates.locked


def test_dialog_without_a_place_name_starts_no_detour(tmp_path: Path) -> None:
    agent = named_agent(tmp_path)
    say(agent, "Solo los entrenadores con", "medallas pueden pasar.")
    assert agent.hinted_map(ROUTE) is None
    agent.gate_lock(("warp", ROUTE, (11, 73)), 1)
    assert agent.detour is None


def test_story_gain_after_the_detour_reopens_the_exits_of_the_scene_map(tmp_path: Path) -> None:
    agent = named_agent(tmp_path)
    agent.cur_badges = 1
    for exit_key in (("warp", ROUTE, (11, 73)), ("conn", ROUTE, "down"), ("conn", (10, 5), "left")):
        agent.gates.lock(exit_key, 1)
    agent.start_detour((10, 10), "test", gate_map=ROUTE)
    snap = snapshot(COURT)
    agent.gain("event", 1, snap, "Evento")                   # the egg / aide scene: a story flag
    assert not agent.gates.is_locked(("warp", ROUTE, (11, 73)), 1)
    assert not agent.gates.is_locked(("conn", ROUTE, "down"), 1)
    assert agent.gates.is_locked(("conn", (10, 5), "left"), 1)   # another map's verdict is untouched
    assert agent.detour is not None and agent.detour["gate_map"] is None


def test_hint_survives_the_fonts_junk_glyph_for_accents(tmp_path: Path) -> None:
    """The dialog reader returns a replacement glyph for 'e with acute' ('CENTRO POK?MON'): matched on consonants."""
    agent = named_agent(tmp_path)
    say(agent, "Compru�balo. Te", "est� esperando en", "el CENTRO POK�MON.")
    assert agent.hinted_map(ROUTE) == (10, 10)
