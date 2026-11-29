"""FireRed Saffron Gym stall ("script/animation; GYM_6_SABRINA; (14, 3, 14, 12)").

The first suspicion was the gym's teleport pads. They are fine: the source topology routes
the entrance to Sabrina's tile over five same-map pads, and the agent really did beat her
(FLAG_BADGE06_GET set at (14, 12)). The stall was bookkeeping. Right after the badge the next
objective is MANSION_SECRET_KEY, whose TEACH_FIELD_MOVE directive (Surf) returns early when no
party Pokemon can carry the HM. That early return sat *before* the milestone accounting, so
GYM_6_SABRINA was never credited: ``metrics.completed_milestones``, the watchdog objective, the
"milestone" checkpoint and the stall memory all stayed on Sabrina, every recovery ladder ended
in a rewind to a checkpoint from before the fight, and Sabrina was re-fought without end.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any

import numpy as np

from core.navigation.warp_topology import HierarchicalWarpGraph, WarpTransition
from core.orchestrator import AresAutonomousOrchestrator
from core.planner.htn_planner import HTNCampaignPlanner

SAFFRON_GYM = (14, 3)
SABRINA_TILE = (14, 12)


def test_source_topology_reaches_sabrina_over_the_teleport_pads() -> None:
    graph = HierarchicalWarpGraph.from_source("firered")
    assert graph.catalog is not None
    entrance = next(edge for edges in graph.adjacency.values() for edge in edges
                    if edge.destination == SAFFRON_GYM and edge.source != SAFFRON_GYM)
    x, y = entrance.destination_xy
    start = x, y, int(graph.catalog.grid(SAFFRON_GYM)[y, x]) >> 12
    route = graph.find_intra_map_route(SAFFRON_GYM, start, SABRINA_TILE)
    assert route, "same-map pads must be modelled as directed source-tile -> destination-tile edges"
    assert all(edge.source == edge.destination == SAFFRON_GYM for edge in route)


def test_same_map_pad_connects_disconnected_rooms() -> None:
    wall = np.ones((3, 7), dtype=np.uint8)
    collision = np.zeros((3, 7), dtype=np.uint8)
    collision[:, 3] = wall[:, 3]
    elevation = np.full((3, 7), 3, dtype=np.uint8)
    behavior = np.zeros((3, 7), dtype=np.uint8)
    graph = HierarchicalWarpGraph([WarpTransition((1, 1), (1, 1), (1, 1), (5, 1))])
    route = graph.find_intra_map_route((1, 1), (0, 1, 3), (6, 1), collision, elevation, behavior)
    assert route is not None and [edge.source_xy for edge in route] == [(1, 1)]
    assert graph.find_intra_map_route((1, 1), (0, 1, 3), (6, 1), collision, elevation, behavior,
                                      completed=frozenset()) is not None
    assert HierarchicalWarpGraph().find_intra_map_route(
        (1, 1), (0, 1, 3), (6, 1), collision, elevation, behavior) is None


def _bookkeeper(completed_before: set[str]) -> tuple[Any, list[dict[str, Any]], list[str]]:
    events: list[dict[str, Any]] = []
    checkpoints: list[str] = []
    me: Any = SimpleNamespace(
        planner=HTNCampaignPlanner(), checkpoint_dir=object(),
        metrics=SimpleNamespace(completed_milestones=sorted(completed_before)),
        _stall_memory={"script|GYM_6_SABRINA": 91}, _rewind_memory={"script|GYM_6_SABRINA": 4},
        _last_milestone="GYM_6_SABRINA", _last_progress_frame=100,
        bridge=SimpleNamespace(frame_count=5000),
        _record=lambda kind, **data: events.append({"kind": kind, **data}),
        save_checkpoint=lambda reason: checkpoints.append(reason))
    return me, events, checkpoints


def _ladder_through(milestone: str) -> set[str]:
    order = [task.milestone_id for task in HTNCampaignPlanner().campaign_dag]
    return set(order[:order.index(milestone)])


def test_boss_is_credited_when_the_next_directive_is_a_blocked_teach() -> None:
    before = _ladder_through("GYM_6_SABRINA")
    me, events, checkpoints = _bookkeeper(before)
    teach = {"mode": "TEACH_FIELD_MOVE", "milestone": "MANSION_SECRET_KEY", "moves": [57], "action": "teach"}
    AresAutonomousOrchestrator._book_milestones(me, frozenset(before | {"GYM_6_SABRINA"}), teach)
    assert "GYM_6_SABRINA" in me.metrics.completed_milestones
    assert [event["milestone"] for event in events if event["kind"] == "milestone_observed"] == ["GYM_6_SABRINA"]
    assert checkpoints == ["milestone"]
    assert not me._stall_memory and not me._rewind_memory  # the Sabrina stall history is obsolete
    assert me._last_milestone == "MANSION_SECRET_KEY" and me._last_progress_frame == 5000


def test_nothing_new_changes_nothing() -> None:
    before = _ladder_through("GYM_6_SABRINA")
    me, events, checkpoints = _bookkeeper(before)
    AresAutonomousOrchestrator._book_milestones(me, frozenset(before), {"mode": "EXECUTE_MILESTONE",
                                                                         "milestone": "GYM_6_SABRINA"})
    assert not events and not checkpoints
    assert me._stall_memory and me._last_progress_frame == 100


def test_blocked_teach_branch_runs_after_the_milestone_bookkeeping() -> None:
    source = inspect.getsource(AresAutonomousOrchestrator._execute_overworld_cycle)
    booked = source.index("self._book_milestones(")
    assert booked < source.index('directive.get("mode") == "TEACH_FIELD_MOVE"')
    assert source.count("self._book_milestones(") == 1
