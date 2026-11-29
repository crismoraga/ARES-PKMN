"""FireRed Route 16 <-> Celadon City ping-pong at the map connection.

Celadon's static route said "train on Route 16 grass (41,7)"; standing on Route 16 the
live grid (Cut tree at (41,11)) had no walkable path to any grass tile, so Route 7 was
chosen, which led back through Celadon, where Route 16 was chosen again, every ~17
frames. Neither the same-map oscillation detector (steps that cross a connection end as
"map_changed", and training directives were exempt) nor any memory of the unusable
ground could stop it.
"""
from __future__ import annotations

from collections import deque
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np

from core.bridge.synthetic_gba_silicon import SyntheticGBASiliconBridge
from core.navigation.source_data import load_map_catalog
from core.orchestrator import _PING_PONG_CHANGES, AresAutonomousOrchestrator
from core.planner.htn_planner import HTNCampaignPlanner

SOURCE = load_map_catalog("firered")
ROUTE16, ROUTE7, CELADON = (SOURCE.by_name[name] for name in ("Route16", "Route7", "CeladonCity"))
_ORDER = [task.milestone_id for task in HTNCampaignPlanner().milestones]
COMPLETED = frozenset(_ORDER[:_ORDER.index("SILPH_GIOVANNI")])  # the campaign state of the live run
PARTY = [{"species": 3, "level": 51, "hp": 156, "maxHP": 156}, {"species": 16, "level": 10, "hp": 30, "maxHP": 30}]
WALLED_EAST = tuple((x, y) for x in range(38, 48) for y in range(0, 20))  # the Cut tree's side of Route 16


def _bridge(key: tuple[int, int], x: int, y: int, blocked: tuple[tuple[int, int], ...] = ()) -> SyntheticGBASiliconBridge:
    bridge = SyntheticGBASiliconBridge(False)
    packed = SOURCE.grid(key)
    collision = ((packed >> 10) & 3).astype(np.uint16)
    for bx, by in blocked:
        collision[by, bx] = 1
    bridge.configure_map(*key, (packed & 1023).astype(np.uint16), collision, (packed >> 12).astype(np.uint16),
                         behaviors=SOURCE.behavior_grid(key))
    bridge.transition_map(*key, x, y, relocate=False)
    return bridge


def _training(planner: HTNCampaignPlanner, bridge: SyntheticGBASiliconBridge) -> dict[str, Any]:
    task = next(task for task in planner.milestones if task.milestone_id == "SILPH_GIOVANNI")
    return planner._training_directive(bridge, replace(task, required_avg_level=52), COMPLETED, PARTY)


def test_unreachable_live_grass_is_remembered_so_celadon_stops_proposing_it() -> None:
    planner = HTNCampaignPlanner()
    assert _training(planner, _bridge(CELADON, 0, 22))["training_route"] == "Route16"
    assert _training(planner, _bridge(ROUTE16, 47, 12))["training_route"] == "Route16"  # open: genuinely fine
    walled = _training(planner, _bridge(ROUTE16, 47, 12, WALLED_EAST))
    assert walled["training_route"] == "Route7" and ROUTE16 in planner.training_bans
    # Back in Celadon the static route to Route 16 is no longer offered: no ping-pong.
    again = _training(planner, _bridge(CELADON, 0, 22))
    assert again["training_route"] == "Route7"
    assert all(entry["route"] != "Route16" for entry in again["training_candidates"])


def test_a_live_path_clears_the_ban_and_bans_expire() -> None:
    planner = HTNCampaignPlanner()
    planner.training_bans[ROUTE16] = 30000
    assert _training(planner, _bridge(CELADON, 0, 22))["training_route"] == "Route7"
    assert _training(planner, _bridge(ROUTE16, 47, 12))["training_route"] == "Route16"  # live evidence wins
    assert ROUTE16 not in planner.training_bans
    banned = planner.ban_training_maps([ROUTE16, CELADON], 0, frames=100)
    assert banned == [ROUTE16] and list(planner.training_bans) == [ROUTE16]  # Celadon has no encounter table
    assert planner._training_banned(ROUTE16, 99) and not planner._training_banned(ROUTE16, 100)
    assert not planner.training_bans  # expired entries are dropped


def _controller(mode: str = "OPTIMAL_TRAINING_CURRICULUM") -> SimpleNamespace:
    tabu: list[Any] = []
    controller = SimpleNamespace(
        bridge=SimpleNamespace(frame_count=0), planner=HTNCampaignPlanner(),
        _map_changes=deque(maxlen=_PING_PONG_CHANGES), _last_directive={"mode": mode},
        _route_commitment=SimpleNamespace(edge="edge", destination_map=ROUTE16), _directive_signature=("stale",),
        records=[], tabu=tabu)
    controller._compact_directive = lambda directive: dict(directive)
    controller._record_throttled = lambda kind, key, interval, **values: controller.records.append((kind, values))

    def veto(edge: Any, reason: str, goal: Any = None) -> bool:
        tabu.append((edge, reason, goal))
        return True
    controller._tabu = veto
    return controller


def _feed(controller: SimpleNamespace, pairs: list[tuple[tuple[int, int], tuple[int, int]]], spacing: int) -> None:
    for source, destination in pairs:
        controller.bridge.frame_count += spacing
        AresAutonomousOrchestrator._note_map_change(controller, source, destination)  # type: ignore[arg-type]


def test_cross_map_ping_pong_bans_the_grass_map_and_vetoes_the_exit() -> None:
    controller = _controller()
    pairs = [(ROUTE16, CELADON), (CELADON, ROUTE16)] * 3
    _feed(controller, pairs[:-1], 17)
    assert not controller.records  # five transitions are still a trip, not a loop
    _feed(controller, pairs[-1:], 17)
    (kind, values), = controller.records
    assert kind == "oscillation_detected" and values["scope"] == "map_ping_pong"
    assert values["banned_training"] == [list(ROUTE16)] and ROUTE16 in controller.planner.training_bans
    assert controller.tabu and controller._route_commitment is None and controller._directive_signature == ()


def test_slow_or_branching_map_sequences_are_not_a_ping_pong() -> None:
    slow = _controller()
    _feed(slow, [(ROUTE16, CELADON), (CELADON, ROUTE16)] * 3, 400)  # 6 changes over 2000 frames
    assert not slow.records
    branching = _controller()
    _feed(branching, [(ROUTE16, CELADON), (CELADON, ROUTE7), (ROUTE7, CELADON), (CELADON, ROUTE16),
                      (ROUTE16, CELADON), (CELADON, ROUTE7)], 17)
    assert not branching.records


def test_outside_training_the_loop_is_vetoed_without_banning_grass() -> None:
    controller = _controller("EXECUTE_MILESTONE")
    _feed(controller, [(ROUTE16, CELADON), (CELADON, ROUTE16)] * 3, 17)
    assert controller.records and controller.records[0][1]["banned_training"] == []
    assert not controller.planner.training_bans and controller.tabu
