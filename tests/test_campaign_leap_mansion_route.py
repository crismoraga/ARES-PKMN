"""Pokemon Mansion: the way to B1F (MANSION_SECRET_KEY) runs through a statue switch.

No ROM. FireRed's pinned map sources are enough: the 1F stairs to B1F stand behind barrier
metatiles that the statues redraw (``FLAG_POKEMON_MANSION_SWITCH_STATE``, an on-load overlay
on every floor), and the 3F holes drop onto the 1F landing beside those stairs. A route search
that only knows the layout as it is now (barriers solid) found no route to 1/62 at all
("campaign_blocked: no source-defined map route").
"""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

from core.navigation.obstacles import FlagSnapshot
from core.navigation.script_gates import ToggledWorld, map_overlay, toggle_switches_by_map
from core.navigation.source_data import load_map_catalog
from core.navigation.warp_topology import HierarchicalWarpGraph, WarpTransition

FLAG = "FLAG_POKEMON_MANSION_SWITCH_STATE"
CINNABAR, FLOOR_1F, FLOOR_2F, FLOOR_3F, FLOOR_B1F = (3, 8), (1, 59), (1, 60), (1, 61), (1, 62)
ENTRANCE_1F = (8, 32)  # the tile in front of the Cinnabar door
SURF_DONE = frozenset({"HM_SURF", "GYM_5_KOGA"})
# Beside the Secret Key (B1F, 5/7): its tile is an item ball.
KEY_ADJACENT = frozenset({(5, 8), (4, 7), (6, 7), (5, 6)})


@pytest.fixture(scope="module")
def graph() -> HierarchicalWarpGraph:
    return HierarchicalWarpGraph.from_source("firered")


class FlagBridge:
    """Just enough of a bridge for FlagSnapshot: one event flag set (or none)."""

    def __init__(self, flag_id: int | None) -> None:
        self.memory_map = SimpleNamespace(flags_offset=0x100, vars_offset=0x100 + 0x120, game="firered")
        self.flag_id = flag_id

    def get_save_block1_dynamic_ptr(self) -> int:
        return 0x1000

    def read_memory(self, address: int, size: int) -> bytes:
        data = bytearray(size)
        if address == 0x1000 + 0x100 and self.flag_id is not None:
            data[self.flag_id >> 3] |= 1 << (self.flag_id & 7)
        return bytes(data)

    def get_inventory(self) -> dict[int, int]:
        return {}


def _flag_id() -> int:
    return int(load_map_catalog("firered").constants[FLAG])


def _presses(route: list[WarpTransition]) -> list[WarpTransition]:
    return [edge for edge in route if edge.toggle_flag]


def test_every_mansion_statue_is_a_toggle_switch() -> None:
    switches = toggle_switches_by_map("firered")
    assert {key for key in switches} == {FLOOR_1F, FLOOR_2F, FLOOR_3F, FLOOR_B1F}
    assert {switch.flag for rows in switches.values() for switch in rows} == {FLAG}
    assert [switch.xy for switch in switches[FLOOR_1F]] == [(5, 5)]
    assert [switch.xy for switch in switches[FLOOR_B1F]] == [(24, 29), (27, 5)]


def test_the_stairs_to_b1f_are_walled_off_until_the_barriers_move(graph: HierarchicalWarpGraph) -> None:
    # 2F: the staircase (27,17) toward the 3F holes is behind barriers in the source layout.
    closed = graph._walking_costs(FLOOR_2F, (6, 14), False)
    assert closed is not None and not math.isfinite(closed.get((27, 17), math.inf))
    # Seen with the switch flag set (RAM), the on-load overlay opens it...
    snapshot = FlagSnapshot(FlagBridge(_flag_id()))  # type: ignore[arg-type]
    assert map_overlay("firered", "PokemonMansion_2F", snapshot)
    opened = graph._walking_costs(FLOOR_2F, (6, 14), False, flags=snapshot)
    assert opened is not None and math.isfinite(opened.get((27, 17), math.inf))
    # ... and so does a plan that presses a statue first, from either state of the flag.
    pressed = graph._walking_costs(FLOOR_2F, (6, 14), False, toggled=frozenset({FLAG}))
    assert pressed is not None and math.isfinite(pressed.get((27, 17), math.inf))
    undone = graph._walking_costs(FLOOR_2F, (6, 14), False, flags=snapshot, toggled=frozenset({FLAG}))
    assert undone is not None and not math.isfinite(undone.get((27, 17), math.inf))


def test_toggled_world_inverts_only_the_named_flag() -> None:
    snapshot = FlagSnapshot(FlagBridge(_flag_id()))  # type: ignore[arg-type]
    assert snapshot.flag(FLAG) is True
    assert ToggledWorld(snapshot, frozenset({FLAG})).flag(FLAG) is False
    assert ToggledWorld(snapshot, frozenset()).flag(FLAG) is True
    assert ToggledWorld(None, frozenset()).flag(FLAG) is False
    assert ToggledWorld(None, frozenset({FLAG})).flag(FLAG) is True


def test_route_to_b1f_presses_one_statue_then_drops_through_the_3f_hole(graph: HierarchicalWarpGraph) -> None:
    route = graph.find_route(FLOOR_1F, FLOOR_B1F, frozenset(), ENTRANCE_1F)
    assert route is not None, "campaign_blocked: no source-defined map route to Pokemon Mansion B1F"
    assert (route[-1].source, route[-1].source_xy, route[-1].destination) == (FLOOR_1F, (25, 27), FLOOR_B1F)
    (press,) = _presses(route)
    assert press.kind == "script" and press.activation == "interact" and press.toggle_flag == FLAG
    assert press.source == press.destination == FLOOR_3F and press.toggle_from is False
    # The statues are bg_event signs that answer only a player facing north: the press is made
    # from the tile south of the statue (pressing A from its side does nothing in the game).
    assert press.direction == "up"
    assert press.destination_xy == (press.source_xy[0], press.source_xy[1] + 1)
    # 3F holes are one-way edges to 1F (landing beside the stairs), taken after the press.
    hole = route[route.index(press) + 1]
    assert (hole.source, hole.destination, hole.destination_xy) == (FLOOR_3F, FLOOR_1F, (19, 22))


def test_route_from_cinnabar_enters_the_mansion_and_uses_the_same_statue(graph: HierarchicalWarpGraph) -> None:
    route = graph.find_route(CINNABAR, FLOOR_B1F, SURF_DONE, (10, 4))
    assert route is not None
    assert [edge.destination for edge in route][:2] == [FLOOR_1F, FLOOR_2F]
    assert len(_presses(route)) == 1
    assert route[-1].destination == FLOOR_B1F


def test_tile_route_reaches_the_secret_key_through_b1f_statues(graph: HierarchicalWarpGraph) -> None:
    # Tile-aware search (what the campaign uses): the key's section of B1F opens only after
    # the arrival layout is undone and redone by B1F's own statues.
    route = graph.find_route_to_tile(FLOOR_1F, FLOOR_B1F, KEY_ADJACENT, frozenset(), ENTRANCE_1F)
    assert route is not None
    presses = _presses(route)
    assert presses[0].source == FLOOR_3F
    assert all(edge.source == FLOOR_B1F for edge in presses[1:]) and len(presses) >= 2
    assert route[-1].source == FLOOR_B1F and route[-1].toggle_flag == FLAG


def test_searches_without_statues_are_unchanged(graph: HierarchicalWarpGraph) -> None:
    route = graph.find_route(FLOOR_1F, FLOOR_2F, frozenset(), ENTRANCE_1F)
    assert route is not None and not _presses(route)
    assert graph.find_route(FLOOR_B1F, FLOOR_B1F, frozenset(), (34, 29)) == []


def test_a_press_edge_goes_stale_once_the_flag_flips(graph: HierarchicalWarpGraph) -> None:
    route = graph.find_route(FLOOR_1F, FLOOR_B1F, frozenset(), ENTRANCE_1F)
    assert route is not None
    (press,) = _presses(route)
    bridge: Any = FlagBridge(_flag_id())  # flag already set: the planned press was done
    assert graph.edge_reachable(press, bridge) is False


def test_a_statue_press_is_not_mistaken_for_a_taken_section_exit(graph: HierarchicalWarpGraph) -> None:
    """The press's arrival tile is the tile the avatar presses from, so standing there is not 'done'."""
    from core.orchestrator import reentry_edge_used

    route = graph.find_route_to_tile(FLOOR_1F, FLOOR_B1F, KEY_ADJACENT, frozenset(), ENTRANCE_1F)
    assert route is not None
    press = next(edge for edge in route if edge.toggle_flag and edge.source == FLOOR_B1F)
    assert not reentry_edge_used(press, press.destination_xy)
