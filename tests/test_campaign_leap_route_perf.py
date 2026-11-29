"""Surf makes whole seas walkable; a failed route search must stay cheap and report progress.

The legacy Emerald worker was killed by ``HeartbeatTimeout`` over and over once
Route 120 became a Surf map: a failed map-to-map search ran one local Dijkstra
for every border tile of every map it could reach (about 1500 of them, ~22 ms
each, repeated by four fallback searches inside one frame step: 135 s).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from core.navigation import warp_topology
from core.navigation.constrained_astar import GbaConstrainedAStar
from core.navigation.source_data import MapKey
from core.navigation.warp_topology import HierarchicalWarpGraph

XY = tuple[int, int]
ROUTE_120: MapKey = (0, 35)
ROUTE_121: MapKey = (0, 36)
COMPLETED = frozenset({"HM_SURF", "GYM_5_NORMAN"})
SURF = frozenset({"surf"})


class _OpenSea:
    """Stand-in for the tile planner: every tile of a map reaches every other one.

    That is what Surf does to the sea routes (one connected component for every
    entry tile). Every way into the ``sealed`` map is cut off: its entrances
    have no walkable approach tile, so it is coarsely reachable but no route
    into it exists.
    """

    def __init__(self, graph: HierarchicalWarpGraph, sealed: MapKey | None) -> None:
        self.graph, self.sealed, self.calls = graph, sealed, 0
        self.tiles: dict[MapKey, tuple[XY, ...]] = {}

    def walk(self, key: MapKey, position: XY, allow_surf: bool, bridge: object = None,
             **_: object) -> dict[XY, float]:
        self.calls += 1
        catalog = self.graph.catalog
        assert catalog is not None
        if key not in self.tiles:
            height, width = catalog.grid(key).shape
            self.tiles[key] = tuple((x, y) for y in range(height) for x in range(width))
        if key == self.sealed:
            return {}
        cut = {tile for edge in self.graph.adjacency.get(key, ()) if edge.destination == self.sealed
               for tile in self.graph._approach_tiles(edge)}
        return {tile: float(abs(tile[0] - position[0]) + abs(tile[1] - position[1]))
                for tile in self.tiles[key] if tile not in cut}


def _fake_world(graph: HierarchicalWarpGraph, monkeypatch: pytest.MonkeyPatch,
                sealed: MapKey | None) -> _OpenSea:
    sea = _OpenSea(graph, sealed)
    monkeypatch.setattr(graph, "_walking_costs", sea.walk)
    return sea


def _far_map(graph: HierarchicalWarpGraph) -> MapKey:
    """A coarsely reachable map far from Route 120 (many maps lie between)."""
    reach = graph._coarsely_reachable(ROUTE_120, COMPLETED)
    return max(reach, key=lambda key: (key[0], key[1]))


def test_failed_search_runs_one_walk_per_map_not_per_entry_tile(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = HierarchicalWarpGraph.from_source("emerald")
    goal = _far_map(graph)
    sea = _fake_world(graph, monkeypatch, goal)
    started = time.monotonic()
    assert graph.find_route(ROUTE_120, goal, COMPLETED, (13, 16), None, hm_usable=SURF) is None
    # Pre-fix this was one walk per distinct (map, entry tile) state (2551 here).
    # Now: the exact prefix, plus about one per map and one per warp arrival tile.
    bound = warp_topology.EXACT_WALKS + 2 * len(graph.adjacency)
    assert sea.calls <= bound, (sea.calls, bound)
    assert time.monotonic() - started < 30
    assert not graph.last_search_truncated

    sea.calls = 0
    assert graph.find_route_to_tile(ROUTE_120, goal, [(1, 1)], COMPLETED, (13, 16), None, SURF) is None
    assert sea.calls <= bound, (sea.calls, bound)


def test_pruning_keeps_routes_reachable(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = HierarchicalWarpGraph.from_source("emerald")
    _fake_world(graph, monkeypatch, None)
    exact = graph.find_route(ROUTE_120, ROUTE_121, COMPLETED, (13, 16), None, hm_usable=SURF)
    assert exact and exact[-1].destination == ROUTE_121
    # Pruning from the very first walk may lose optimality, never reachability.
    monkeypatch.setattr(warp_topology, "EXACT_WALKS", 0)
    pruned = graph.find_route(ROUTE_120, ROUTE_121, COMPLETED, (13, 16), None, hm_usable=SURF)
    assert pruned and pruned[-1].destination == ROUTE_121
    tiled = graph.find_route_to_tile(ROUTE_120, ROUTE_121, [(1, 1)], COMPLETED, (13, 16), None, SURF)
    assert tiled and tiled[-1].destination == ROUTE_121


def test_entry_outside_every_earlier_walk_is_still_walked(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = HierarchicalWarpGraph.from_source("emerald")
    monkeypatch.setattr(warp_topology, "EXACT_WALKS", 0)
    walks: list[tuple[MapKey, XY]] = []

    def walk(key: MapKey, position: XY, allow_surf: bool, bridge: object = None, **_: object) -> dict[XY, float]:
        walks.append((key, position))
        return {position: 0.0}  # every entry tile is its own component

    monkeypatch.setattr(graph, "_walking_costs", walk)
    assert graph.find_route(ROUTE_120, ROUTE_121, COMPLETED, (13, 16), None) is None
    assert walks == [(ROUTE_120, (13, 16))]
    walked = {ROUTE_120: [{(38, 66): 0.0, (20, 20): 1.0, (13, 16): 2.0}]}
    assert graph._covered_by_walk(ROUTE_120, (20, 20), walked)  # elevation 1, inside the walk
    assert not graph._covered_by_walk(ROUTE_120, (21, 20), walked)  # not in the walk
    assert not graph._covered_by_walk(ROUTE_120, (13, 16), walked)  # elevation 15 keeps the avatar's own
    # A teleporter tile is never covered: a walk leaves it but does not cross it.
    warp = next(edge for edge in graph.adjacency[ROUTE_120] if edge.kind == "warp")
    assert not graph._covered_by_walk(ROUTE_120, warp.source_xy, {ROUTE_120: [{warp.source_xy: 0.0}]})


def test_search_deadline_ends_the_search_and_reports_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = HierarchicalWarpGraph.from_source("emerald")
    goal = _far_map(graph)
    _fake_world(graph, monkeypatch, goal)
    beats: list[float] = []
    graph.search_progress = lambda: beats.append(time.monotonic())
    graph.search_deadline_seconds = 0.0
    assert graph.find_route(ROUTE_120, goal, COMPLETED, (13, 16), None, hm_usable=SURF) is None
    assert graph.last_search_truncated and beats
    graph.search_deadline_seconds = 60.0
    assert graph.find_route(ROUTE_120, goal, COMPLETED, (13, 16), None, hm_usable=SURF) is None
    assert not graph.last_search_truncated


def test_source_walk_cache_is_lru(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = HierarchicalWarpGraph.from_source("emerald")
    monkeypatch.setattr(warp_topology, "SOURCE_WALK_CACHE", 3)
    hot = graph._walking_costs(ROUTE_120, (39, 66), True, None)
    assert hot
    for y in (54, 51, 48, 45, 42):
        graph._walking_costs(ROUTE_120, (39, y), True, None)
        assert graph._walking_costs(ROUTE_120, (39, 66), True, None) is hot  # a hit keeps it fresh


def test_search_heartbeat_is_rate_limited(tmp_path: Path) -> None:
    from scripts import run_campaign

    class Bridge:
        frame_count = 1241769

    class Controller:
        bridge = Bridge()

    beat = run_campaign._search_heartbeat(Controller(), tmp_path, 3, interval=1000.0)  # type: ignore[arg-type]
    beat()
    written = json.loads((tmp_path / "heartbeat.json").read_text(encoding="utf-8"))
    assert written["phase"] == "running" and written["frames"] == 1241769 and written["restart_count"] == 3
    (tmp_path / "heartbeat.json").unlink()
    beat()  # within the interval: nothing written
    assert not (tmp_path / "heartbeat.json").exists()


def test_surf_still_crosses_the_shore_boundary() -> None:
    collision = np.zeros((1, 6), dtype=np.uint16)
    elevation = np.array([[3, 3, 1, 1, 3, 3]], dtype=np.uint16)
    behavior = np.array([[0, 0, 0x15, 0x15, 0, 0]], dtype=np.uint16)
    planner = GbaConstrainedAStar(collision, elevation, behavior, "emerald", allow_surf=True)
    assert planner.find_optimal_path((0, 0, 3), (5, 0)) is not None
