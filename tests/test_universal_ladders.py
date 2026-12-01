"""Universal player: split caves (Mt. Moon). Entries are per destination warp, a map's size follows the latest
look at it, and a map-id flip is settled against the data in RAM at that moment (not a drifting stored signature)."""
from __future__ import annotations

from typing import Any

import numpy as np

from ares_u.universal.adapter import GameAdapter
from ares_u.universal.model import FLOOR, WARP_CELL, MapInfo, Warp
from ares_u.universal.world import World

ROUTE4, F1, B1F, B2F = (0, 15), (0, 59), (0, 60), (0, 61)


def info(key: Any, width: int, height: int, warps: list[Warp]) -> MapInfo:
    grid = np.full((height, width), FLOOR, dtype=np.int8)
    for w in warps:
        grid[w.y, w.x] = WARP_CELL
    return MapInfo(key=key, width=width, height=height, grid=grid, warps=warps, connections=[], signs=[], name="m")


def test_entry_per_destination_warp() -> None:
    world = World()
    world.observe(info(F1, 40, 36, [Warp(14, 35, ROUTE4, 1), Warp(15, 35, ROUTE4, 1), Warp(5, 5, B1F, 0),
                                    Warp(17, 11, B1F, 2)]), [], 5, 5)
    assert world.entry_id("warp", F1, (14, 35)) == world.entry_id("warp", F1, (15, 35))   # one doorway
    assert world.entry_id("warp", F1, (5, 5)) != world.entry_id("warp", F1, (17, 11))    # two ladders
    assert world.entry_id("conn", ROUTE4, "right") == "conn:0.15"
    assert world.entry_id("warp", B2F, (1, 1)) == "warp:0.61@1,1"                        # unknown map: by cell


def test_route_uses_the_ladder_that_reaches_the_exit() -> None:
    """B1F is split in sections: from B2F only one ladder lands in the one holding the exit to Route 4 east."""
    world = World()
    world.observe(info(B2F, 28, 28, [Warp(25, 9, B1F, 2), Warp(5, 7, B1F, 6)]), [], 1, 1)
    world.observe(info(B1F, 28, 28, [Warp(25, 9, F1, 3), Warp(23, 3, B2F, 3), Warp(27, 3, ROUTE4, 2)]), [], 1, 1)
    world.observe(info(ROUTE4, 90, 18, [Warp(24, 5, B1F, 7)]), [], 1, 1)
    for _ in range(2):  # the section entered by B2F's first ladder holds neither (23, 3) nor (27, 3)
        world.note_link(B1F, world.entry_id("warp", B2F, (25, 9)), ("warp", (27, 3)), False)
        world.note_link(B1F, world.entry_id("warp", B2F, (25, 9)), ("warp", (23, 3)), False)
    routes = world.route(B2F, entry=None)
    assert routes[ROUTE4][1] == ("warp", (5, 7))     # through the other ladder, not the first one
    # with a single entry per map (the old behaviour) both ladders would share the verdict and Route 4 vanish
    world.note_link(B1F, world.entry_id("warp", B2F, (5, 7)), ("warp", (27, 3)), False)
    world.note_link(B1F, world.entry_id("warp", B2F, (5, 7)), ("warp", (27, 3)), False)
    assert ROUTE4 not in world.route(B2F, entry=None)


def test_map_size_follows_the_latest_look() -> None:
    world = World()
    world.observe(info(F1, 90, 18, []), [], 1, 1)       # first look still showed Route 4's header
    memory = world.observe(info(F1, 40, 36, [Warp(14, 35, ROUTE4, 1)]), [], 14, 34)
    assert (memory.width, memory.height) == (40, 36)


class StubBridge:
    def __init__(self, owner: "StubAdapter") -> None:
        self.owner = owner

    def step_frame(self) -> None:
        self.owner.frame += 1


StubAdapter0: Any = type("StubAdapter0", (GameAdapter,), {n: (lambda self, *a, **k: None) for n in GameAdapter.__abstractmethods__})


class StubAdapter(StubAdapter0):  # type: ignore[misc]
    """Map id flips at frame 0; the new header/blocks arrive at frame 31 (Gen 1 through a door)."""

    def __init__(self) -> None:
        self.frame = 0
        self.bridge = StubBridge(self)
        self._settled_key = (0, 68)
        self._settled_sig = b"settled-then-drifted-away"
        self.settle_waits = self.settle_timeouts = 0

    def position(self) -> tuple[Any, int, int]:
        return (0, 15), 3, 7

    def map_signature(self) -> bytes:
        return b"new-map" if self.frame >= 31 else b"previous-map-data"

    def set_keys(self, keys: int) -> None:
        pass

    def invalidate(self) -> None:
        pass


def test_settle_waits_for_the_load_even_if_the_stored_signature_drifted() -> None:
    adapter = StubAdapter()
    assert adapter.ensure_settled() is True
    assert adapter.frame >= 31 and adapter.map_signature() == b"new-map"
    assert adapter.settle_timeouts == 0
