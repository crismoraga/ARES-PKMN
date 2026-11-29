"""Surf, once taught, must open the river routes (Route 118 -> Weather Institute stall).

After Swampert learned Surf the legacy campaign still reported
"no source-defined map route" from Petalburg to the Route 119 Weather
Institute and stalled for hours: the tile planner applied the ordinary
elevation-mismatch wall to the shore/water boundary (land 3, water 1), so
``allow_surf`` never made any river crossable.
"""
from __future__ import annotations

import numpy as np

from core.navigation.constrained_astar import GbaConstrainedAStar
from core.navigation.warp_topology import HierarchicalWarpGraph

OCEAN, POND, WATERFALL = 0x15, 0x10, 0x13


def _river(behavior: int = OCEAN, far_bank: int = 3) -> GbaConstrainedAStar:
    """Row of tiles: west bank (3), two water tiles (1), east bank."""
    collision = np.zeros((1, 6), dtype=np.uint8)
    elevation = np.array([[3, 3, 1, 1, far_bank, far_bank]], dtype=np.uint8)
    behaviors = np.array([[0, 0, behavior, behavior, 0, 0]], dtype=np.uint8)
    return GbaConstrainedAStar(collision, elevation, behaviors, "emerald", allow_surf=True)


def test_surf_crosses_land_water_elevation_mismatch() -> None:
    planner = _river()
    assert planner.find_optimal_path((0, 0, 3), (5, 0)) == [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0)]
    blocked = GbaConstrainedAStar(planner.collision, planner.elevation, planner.behavior, "emerald")
    assert blocked.find_optimal_path((0, 0, 3), (5, 0)) is None


def test_surf_cannot_land_off_elevation_three() -> None:
    # CanStopSurfing only accepts a shore at elevation 3.
    assert _river(far_bank=4).find_optimal_path((0, 0, 3), (5, 0)) is None


def test_surf_never_climbs_waterfalls() -> None:
    assert _river(WATERFALL).find_optimal_path((0, 0, 3), (5, 0)) is None


def test_petalburg_reaches_weather_institute_with_surf() -> None:
    graph = HierarchicalWarpGraph.from_source("emerald")
    completed = frozenset({"HM_SURF", "GYM_5_NORMAN"})
    # Route 118 (0, 33), entered from Mauville at its west edge; the Route 119
    # exits at the north edge lie beyond a river.
    walking = graph._walking_costs((0, 33), (0, 11), True, None)
    assert walking is not None and (57, 0) in walking
    route = graph.find_route((8, 4), (32, 1), completed, (7, 4), None, hm_usable=frozenset({"surf"}))
    assert route is not None and route[-1].destination == (32, 1)
    assert graph._walking_costs((0, 33), (0, 11), False, None).get((57, 0)) is None  # type: ignore[union-attr]
