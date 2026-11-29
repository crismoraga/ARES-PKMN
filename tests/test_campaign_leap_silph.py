"""FireRed Silph Co.: card-key doors are unlockable obstacles, not walls, once the key is in the bag.

Regression for the 7 hour SILPH_GIOVANNI stall: Giovanni's corridor on 11F is a
different section than the elevator/stairs arrival (7,2); it is entered only from
the 7F warp pad, and the route there crosses the 3F door (FLAG_SILPH_3F_DOOR_2).
Doors are collision overlays of on-load scripts, so every tile-aware route failed
and the planner fell back to the map-level route that lands in the wrong section.
"""
from __future__ import annotations

import numpy as np
import pytest

from core.bridge.synthetic_gba_silicon import SyntheticGBASiliconBridge
from core.navigation.obstacles import FlagSnapshot
from core.navigation.script_gates import card_doors_by_map, closed_card_doors, map_overlay
from core.navigation.source_data import load_map_catalog
from core.navigation.warp_topology import HierarchicalWarpGraph
from core.orchestrator import AresAutonomousOrchestrator

SOURCE = load_map_catalog("firered")
F11, F10, F3 = (SOURCE.by_name[f"SilphCo_{floor}F"] for floor in (11, 10, 3))
GIOVANNI_TRIGGER = [(5, 15)]
ARRIVAL_11F = (7, 2)
DOOR_FLAG = "FLAG_SILPH_3F_DOOR_2"
DIRECTIVE = {"mode": "EXECUTE_MILESTONE", "dest": (*F11, (5, 15)), "action": "trigger", "reason": "test",
             "milestone": "SILPH_GIOVANNI", "puzzle": "silph_teleporters"}


def _bridge(key: tuple[int, int], x: int, y: int, card_key: bool, open_flags: tuple[str, ...] = ()
            ) -> SyntheticGBASiliconBridge:
    """The map as the avatar sees it: source layout plus the walls its on-load script places."""
    bridge = SyntheticGBASiliconBridge(False)
    packed = SOURCE.grid(key)
    collision = ((packed >> 10) & 3).astype(np.uint16)
    bridge.configure_map(*key, (packed & 1023).astype(np.uint16), collision, (packed >> 12).astype(np.uint16),
                         behaviors=SOURCE.behavior_grid(key))
    bridge.transition_map(*key, x, y, relocate=False)
    bridge.configure_inventory({int(SOURCE.constants["ITEM_CARD_KEY"]): 1} if card_key else {})
    flags = bridge.memory_map.flags_offset
    base = bridge.get_save_block1_dynamic_ptr() + flags
    for name in open_flags:
        flag = int(SOURCE.constants[name])
        bridge.write_memory(base + (flag >> 3), bytes([bridge.read_memory(base + (flag >> 3), 1)[0] | 1 << (flag & 7)]))
    for tx, ty, value in map_overlay("firered", str(SOURCE.maps[key]["name"]), FlagSnapshot(bridge)):
        collision[ty, tx] = value
    bridge.configure_map(*key, (packed & 1023).astype(np.uint16), collision, (packed >> 12).astype(np.uint16),
                         behaviors=SOURCE.behavior_grid(key))
    bridge.transition_map(*key, x, y, relocate=False)
    return bridge


def _controller(bridge: SyntheticGBASiliconBridge, graph: HierarchicalWarpGraph) -> AresAutonomousOrchestrator:
    controller = AresAutonomousOrchestrator(bridge=bridge, online_learning=False)
    controller.native, controller.topology = True, graph
    controller.planner.get_active_directive = lambda bridge, party: dict(DIRECTIVE)  # type: ignore[method-assign,assignment]
    return controller


@pytest.fixture(scope="module")
def graph() -> HierarchicalWarpGraph:
    return HierarchicalWarpGraph.from_source("firered")


def test_card_doors_are_derived_from_the_unlock_scripts() -> None:
    doors = card_doors_by_map("firered")
    assert {door.map_name for rows in doors.values() for door in rows} >= {"SilphCo_3F", "SilphCo_11F"}
    door = next(door for door in doors[F3] if door.flag == DOOR_FLAG)
    assert door.script == "SilphCo_3F_EventScript_Door2" and (21, 12) in door.tiles
    assert card_doors_by_map("emerald") == {}
    bridge = _bridge(F3, 28, 2, True)
    try:
        assert DOOR_FLAG in {door.flag for door in closed_card_doors("firered", F3, FlagSnapshot(bridge))}
    finally:
        bridge.close()


def test_giovanni_section_needs_the_card_key_and_only_the_3f_door(graph: HierarchicalWarpGraph) -> None:
    keyless = _bridge(F11, *ARRIVAL_11F, card_key=False)
    keyed = _bridge(F11, *ARRIVAL_11F, card_key=True)
    try:
        graph.set_unlockable_doors(True)
        assert graph.find_route_to_tile(F11, F11, GIOVANNI_TRIGGER, current_xy=ARRIVAL_11F, bridge=keyless) is None
        route = graph.find_route_to_tile(F11, F11, GIOVANNI_TRIGGER, current_xy=ARRIVAL_11F, bridge=keyed)
        assert route is not None and route[0].source_xy == ARRIVAL_11F
        names = [SOURCE.maps[edge.destination]["name"] for edge in route]
        assert "SilphCo_3F" in names and names[-2:] == ["SilphCo_7F", "SilphCo_11F"]
        assert route[-1].destination_xy == (2, 5)  # the 7F warp pad, west section
        crossing = graph.first_closed_door(F11, F11, route, ARRIVAL_11F, GIOVANNI_TRIGGER, bridge=keyed)
        assert crossing is not None and crossing[0].flag == DOOR_FLAG and crossing[1] in crossing[0].tiles
        graph.set_unlockable_doors(False)
        # Walking itself still treats closed doors as walls.
        assert graph.find_route_to_tile(F11, F11, GIOVANNI_TRIGGER, current_xy=ARRIVAL_11F, bridge=keyed) is None
    finally:
        graph.set_unlockable_doors(False)
        keyless.close()
        keyed.close()


def test_once_both_doors_are_open_the_ordinary_route_exists(graph: HierarchicalWarpGraph) -> None:
    bridge = _bridge(F11, *ARRIVAL_11F, card_key=True, open_flags=(DOOR_FLAG, "FLAG_SILPH_11F_DOOR"))
    try:
        route = graph.find_route_to_tile(F11, F11, GIOVANNI_TRIGGER, current_xy=ARRIVAL_11F, bridge=bridge)
        assert route is not None and SOURCE.maps[route[-1].source]["name"] == "SilphCo_7F"
    finally:
        bridge.close()


def test_the_west_section_of_11f_needs_its_own_door_for_the_trigger(graph: HierarchicalWarpGraph) -> None:
    """After the pad (2,5) the trigger lies behind the 11F door: open it from the corridor beside it."""
    bridge = _bridge(F11, 2, 5, card_key=True, open_flags=(DOOR_FLAG,))
    controller = _controller(bridge, graph)
    try:
        assert graph.find_route_to_tile(F11, F11, GIOVANNI_TRIGGER, current_xy=(2, 5), bridge=bridge) is None
        controller._execute_overworld_cycle()
        override = controller._door_override
        assert override is not None and override[0] == F11
        assert override[1]["script"] == "SilphCo_11F_EventScript_Door" and override[1]["action"] == "interact"
        assert "puzzle_engaged" not in [event["kind"] for event in controller.audit]
        controller._execute_overworld_cycle()
        assert controller._last_directive["mode"] == "UNLOCK_GATE"
    finally:
        controller.close()


def test_orchestrator_leaves_11f_toward_the_door_instead_of_puzzling(graph: HierarchicalWarpGraph) -> None:
    bridge = _bridge(F11, *ARRIVAL_11F, card_key=True)
    controller = _controller(bridge, graph)
    try:
        controller._execute_overworld_cycle()
        kinds = [event["kind"] for event in controller.audit]
        assert "card_door_unlock" in kinds and "section_reentry" in kinds and "puzzle_engaged" not in kinds
        assert controller._reentry is not None and controller._reentry[1].destination == F10
    finally:
        controller.close()


def test_orchestrator_without_the_key_does_not_invent_a_door_route(graph: HierarchicalWarpGraph) -> None:
    bridge = _bridge(F11, *ARRIVAL_11F, card_key=False)
    controller = _controller(bridge, graph)
    try:
        controller._execute_overworld_cycle()
        kinds = [event["kind"] for event in controller.audit]
        assert "card_door_unlock" not in kinds and controller._door_override is None
    finally:
        controller.close()


def test_orchestrator_opens_the_3f_door_from_the_east_corridor(graph: HierarchicalWarpGraph) -> None:
    bridge = _bridge(F3, 28, 2, card_key=True)
    controller = _controller(bridge, graph)
    try:
        coords = bridge.get_player_coords_and_map()
        transition = controller._choose_transition(F3, F11, coords, frozenset(), frozenset(), False,
                                                   frozenset(GIOVANNI_TRIGGER))
        assert transition is None
        unlock = controller._pending_unlock
        assert unlock is not None and unlock["action"] == "interact" and unlock["flag"] == DOOR_FLAG
        assert tuple(unlock["dest"][:2]) == F3 and unlock["script"] == "SilphCo_3F_EventScript_Door2"
        controller._execute_overworld_cycle()
        assert controller._last_directive["mode"] == "UNLOCK_GATE"
        assert tuple(controller._last_directive["dest"][:2]) == F3
    finally:
        controller.close()


def test_orchestrator_routes_toward_the_door_from_another_floor(graph: HierarchicalWarpGraph) -> None:
    bridge = _bridge(F10, 8, 5, card_key=True)
    controller = _controller(bridge, graph)
    try:
        coords = bridge.get_player_coords_and_map()
        transition = controller._choose_transition(F10, F11, coords, frozenset(), frozenset(), False,
                                                   frozenset(GIOVANNI_TRIGGER))
        assert transition is not None and transition.destination != F11
        assert controller._door_unlock is not None and controller._door_unlock["map_name"] == "SilphCo_3F"
        assert controller._pending_unlock is None
    finally:
        controller.close()
