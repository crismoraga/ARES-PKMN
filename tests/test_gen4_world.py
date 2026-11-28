"""ROM world-map parsing and path planning for Gen 4 (synthetic blobs; ROM checks skip when absent)."""
from __future__ import annotations

import struct

import numpy as np
import pytest

from ares_u.gen4.worldmap import COLLISION, World, parse_events, parse_matrix


def _events_blob() -> bytes:
    bg = struct.pack("<I", 1) + bytes(20)
    obj = struct.pack("<I", 1) + struct.pack("<14Hi", 3, 26, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 8, 4, 0)
    warps = struct.pack("<I", 2) + struct.pack("<4HI", 8, 12, 418, 1, 0) + struct.pack("<4HI", 2, 10, 421, 0, 0)
    coords = struct.pack("<I", 1) + struct.pack("<8H", 7, 110, 857, 4, 1, 0, 1, 0x4000)
    return bg + obj + warps + coords


def test_parse_events_reads_npcs_warps_and_triggers() -> None:
    ev = parse_events(_events_blob())
    assert [(n.gfx, n.script, n.x, n.z) for n in ev.npcs] == [(26, 1, 8, 4)]
    assert [(w.x, w.z, w.dest, w.dest_warp) for w in ev.warps] == [(8, 12, 418, 1), (2, 10, 421, 0)]
    (t,) = ev.triggers
    assert (t.x, t.z, t.w, t.h) == (110, 857, 4, 1)
    assert t.covers(113, 857) and not t.covers(114, 857) and not t.covers(110, 858)


def test_parse_matrix_with_headers_and_altitudes() -> None:
    blob = bytes([2, 1, 1, 1, 3]) + b"abc" + struct.pack("<2H", 342, 418) + bytes(2) + struct.pack("<2H", 5, 0xFFFF)
    assert parse_matrix(blob) == (2, 1, [342, 418], [5, 0xFFFF])


def _toy_world(grid: np.ndarray) -> World:
    world = object.__new__(World)
    world.matrix_id = [1, 1]
    world._grids = {1: grid.astype(np.uint16)}
    return world


def test_path_goes_around_walls_and_learned_blocks() -> None:
    g = np.zeros((5, 5), np.uint16)
    g[1:4, 2] = COLLISION        # wall in column 2, open at rows 0 and 4
    world = _toy_world(g)
    path = world.path(0, (0, 2), [(4, 2)], goal_walkable=True)
    assert path is not None and len(path) == 8
    blocked = {((1, 1), "up"), ((1, 0), "right")}
    detour = world.path(0, (0, 2), [(4, 2)], blocked=blocked, goal_walkable=True)
    assert detour is not None and "down" in detour
    # a non-walkable goal (door, counter) is entered with the last step
    assert world.path(0, (1, 2), [(2, 2)]) == ["right"]
    assert world.path(0, (1, 2), [(2, 2)], avoid={(2, 2)}) is None


def test_path_respects_ledges_one_way() -> None:
    g = np.zeros((3, 3), np.uint16)
    g[1, :] = COLLISION | 0x3B   # south-facing ledge row
    world = _toy_world(g)
    assert world.path(0, (1, 0), [(1, 2)], goal_walkable=True) == ["down"]   # jump over the ledge
    assert world.path(0, (1, 2), [(1, 0)], goal_walkable=True) is None       # cannot climb back


def test_platino_rom_world_routes_to_first_gym() -> None:
    from ares_u.gal.games import GAMES

    if not GAMES["platino"].rom.exists():
        pytest.skip("Platino ROM not available")
    from ares_u.gen4.worldmap import load_world

    w = load_world("platino")
    assert w.names[342] == "R201" and w.names[418] == "T02" and w.names[47] == "C03GYM0101"
    assert (8, 4, 414) in [(x.x, x.z, x.dest) for x in w.events(415).warps]   # bedroom stairs (RAM-verified)
    assert w.zone_at(110, 857) == 342 and w.zone_at(160, 845) == 418
    assert w.route(342, 47) == [342, 418, 343, 3, 344, 45, 47]
    path = w.path(342, (110, 857), w.exits_to(342, 418))
    assert path is not None and 40 < len(path) < 120
