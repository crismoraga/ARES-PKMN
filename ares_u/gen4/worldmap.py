"""Gen 4 world model read from the user's ROM: zones, warps, NPCs, triggers and per-tile collision.

Everything comes from NitroFS (verified on Platino, see ``artifacts/gen4/NOTES.md``):

* zone names ``fielddata/maptable/mapname.bin`` (16 bytes each, e.g. 342 ``R201``, 418 ``T02``);
* zone headers: 593 x 24 bytes in the decompressed arm9 at ``+0xE60B0`` (RAM ``0x020E60B0``), with the map
  matrix id at +2 and the event archive id at +0x10;
* events ``fielddata/eventdata/zone_event.narc``: bg events (20 B), objects (32 B, x/z at +24/+26), warps
  (12 B: x, z, destination zone, destination warp) and coordinate triggers (16 B). Outdoor coordinates are
  global tiles, the same numbers as the save-block Location the adapter reads;
* matrices ``fielddata/mapmatrix/map_matrix.narc`` (file 0 = the 30 x 30 Sinnoh overworld) and land data
  ``fielddata/land_data/land_data.narc``: u16 attributes per tile (32 x 32 per cell), bit 15 = collision,
  low byte = tile behaviour (0x02 tall grass, 0x5e/0x5f stairs, 0x65 door mat ...).

:class:`World` turns this into BFS paths (``path``) over walkable tiles, avoiding learned blocked edges.
"""
from __future__ import annotations

import json
import struct
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
from numpy.typing import NDArray

from ares_u.gen4.romdata import NitroFS, narc_files

Tile = tuple[int, int]
DIRS = ("up", "down", "left", "right")
DELTA = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
HEADER_TABLE = {"platino": 0xE60B0}  # offset inside the decompressed arm9 (load address 0x02000000)
ZONES = {"platino": 593, "heartgold": 540}
# HeartGold's arm9 is compressed in the ROM: the (matrix, events) pairs were read from RAM 0x020F6BC8
# (24-byte headers, matrix +4, events +16; verified with New Bark 60 -> lab 61 / house 63 -> bedroom 64).
HG_HEADERS = Path(__file__).resolve().parent / "hg_zone_headers.json"
PATHS = {"platino": ("fielddata/eventdata/zone_event.narc", "fielddata/mapmatrix/map_matrix.narc",
                     "fielddata/land_data/land_data.narc"),
         "heartgold": ("a/0/3/2", "a/0/4/1", "a/0/6/5")}
LAND_ATTR_OFFSET = {"platino": 16, "heartgold": 20}  # HG land files carry an extra 0x1234 word
COLLISION = 0x8000
GRASS = {0x02, 0x03}
WATER = {0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x19, 0x1A}
LEDGE = {0x38: "right", 0x39: "left", 0x3A: "up", 0x3B: "down"}  # only crossable in that direction


@dataclass(frozen=True)
class Warp:
    x: int
    z: int
    dest: int
    dest_warp: int


@dataclass(frozen=True)
class NPC:
    local_id: int
    gfx: int
    script: int
    x: int
    z: int


@dataclass(frozen=True)
class Trigger:
    x: int
    z: int
    w: int
    h: int

    def covers(self, x: int, z: int) -> bool:
        return self.x <= x < self.x + self.w and self.z <= z < self.z + self.h


@dataclass(frozen=True)
class ZoneEvents:
    npcs: tuple[NPC, ...]
    warps: tuple[Warp, ...]
    triggers: tuple[Trigger, ...]


def parse_events(blob: bytes) -> ZoneEvents:
    off = 0
    n_bg = struct.unpack_from("<I", blob, off)[0]
    off += 4 + 20 * n_bg
    n_obj = struct.unpack_from("<I", blob, off)[0]
    off += 4
    npcs = []
    for k in range(n_obj):
        f = struct.unpack_from("<14H", blob, off + 32 * k)
        npcs.append(NPC(f[0], f[1], f[5], f[12], f[13]))
    off += 32 * n_obj
    n_warp = struct.unpack_from("<I", blob, off)[0]
    off += 4
    warps = [Warp(*struct.unpack_from("<4H", blob, off + 12 * k)) for k in range(n_warp)]
    off += 12 * n_warp
    n_coord = struct.unpack_from("<I", blob, off)[0] if off + 4 <= len(blob) else 0
    off += 4
    triggers = []
    for k in range(n_coord):
        f = struct.unpack_from("<8H", blob, off + 16 * k)
        triggers.append(Trigger(f[1], f[2], f[3], f[4]))
    return ZoneEvents(tuple(npcs), tuple(warps), tuple(triggers))


def parse_matrix(blob: bytes) -> tuple[int, int, list[int] | None, list[int]]:
    w, h, has_headers, has_alt, name_len = blob[:5]
    off = 5 + name_len
    headers = None
    if has_headers:
        headers = list(struct.unpack_from(f"<{w * h}H", blob, off))
        off += 2 * w * h
    if has_alt:
        off += w * h
    land = list(struct.unpack_from(f"<{w * h}H", blob, off))
    return w, h, headers, land


class World:
    """ROM-derived map knowledge for one game (Platino)."""

    def __init__(self, rom: bytes, game: str = "platino") -> None:
        if game not in ZONES:
            raise NotImplementedError(f"world map not mapped for {game}")
        fs = NitroFS(rom)
        n = ZONES[game]
        names = fs.read("fielddata/maptable/mapname.bin")
        self.names = [names[i * 16:(i + 1) * 16].split(b"\0")[0].decode("ascii", "replace") for i in range(n)]
        if game in HEADER_TABLE:
            base = struct.unpack_from("<I", rom, 0x20)[0] + HEADER_TABLE[game]
            self.matrix_id = [struct.unpack_from("<H", rom, base + 24 * i + 2)[0] for i in range(n)]
            self.events_id = [struct.unpack_from("<H", rom, base + 24 * i + 16)[0] for i in range(n)]
        else:
            table = json.loads(HG_HEADERS.read_text(encoding="utf-8"))
            self.matrix_id = [int(r[0]) for r in table]
            self.events_id = [int(r[1]) for r in table]
        self.attr_offset = LAND_ATTR_OFFSET[game]
        events, matrices, land = PATHS[game]
        self._events = narc_files(fs.read(events))
        self._matrices = narc_files(fs.read(matrices))
        self._land = narc_files(fs.read(land))
        self._grids: dict[int, NDArray[np.uint16]] = {}
        w, h, headers, _ = parse_matrix(self._matrices[0])
        self.ow_size = (w, h)
        self.ow_headers = headers or [0] * (w * h)

    # ------------------------------------------------------------------ zones
    def outdoor(self, zone: int) -> bool:
        return bool(self.matrix_id[zone] == 0)

    @lru_cache(maxsize=None)
    def events(self, zone: int) -> ZoneEvents:
        return parse_events(self._events[self.events_id[zone]])

    def zone_at(self, x: int, z: int) -> int:
        """Overworld zone of a global tile (0 when outside a named cell)."""
        w, h = self.ow_size
        cx, cz = x // 32, z // 32
        if not (0 <= cx < w and 0 <= cz < h):
            return 0
        return self.ow_headers[cz * w + cx]

    def zone_cells(self, zone: int) -> list[tuple[int, int]]:
        w, _ = self.ow_size
        return [(i % w, i // w) for i, hid in enumerate(self.ow_headers) if hid == zone]

    def grid_key(self, zone: int) -> int:
        """Zones sharing a grid (all outdoor zones share the overworld, key 0)."""
        return int(self.matrix_id[zone])

    def grid(self, zone: int) -> NDArray[np.uint16]:
        """Attribute grid [z, x] for the zone's matrix; missing cells are collision."""
        key = self.grid_key(zone)
        if key not in self._grids:
            w, h, _, land = parse_matrix(self._matrices[key])
            grid = np.full((h * 32, w * 32), COLLISION, np.uint16)
            for i, land_id in enumerate(land):
                if land_id == 0xFFFF or land_id >= len(self._land):
                    continue
                attrs = np.frombuffer(self._land[land_id], np.uint16, count=1024, offset=self.attr_offset).reshape(32, 32)
                cx, cz = i % w, i // w
                grid[cz * 32:(cz + 1) * 32, cx * 32:(cx + 1) * 32] = attrs
            self._grids[key] = grid
        return self._grids[key]

    def behaviour(self, zone: int, x: int, z: int) -> int:
        g = self.grid(zone)
        if not (0 <= z < g.shape[0] and 0 <= x < g.shape[1]):
            return -1
        return int(g[z, x] & 0xFF)

    def walkable(self, zone: int, x: int, z: int) -> bool:
        g = self.grid(zone)
        if not (0 <= z < g.shape[0] and 0 <= x < g.shape[1]):
            return False
        a = int(g[z, x])
        return not (a & COLLISION) and (a & 0xFF) not in WATER

    def grass_tiles(self, zone: int) -> list[Tile]:
        g = self.grid(zone)
        zs, xs = np.nonzero(np.isin(g & 0xFF, list(GRASS)) & ((g & COLLISION) == 0))
        tiles = [(int(x), int(z)) for z, x in zip(zs, xs)]
        if self.outdoor(zone):
            tiles = [t for t in tiles if self.zone_at(*t) == zone]
        return tiles

    # ------------------------------------------------------------------ paths
    def path(self, zone: int, start: Tile, goals: Iterable[Tile], blocked: set[tuple[Tile, str]] | None = None,
             avoid: set[Tile] | None = None, limit: int = 60000, goal_walkable: bool = False) -> list[str] | None:
        """BFS from ``start`` to any goal tile. Goals may be non-walkable (a warp door, a counter): the path then
        ends by stepping into it unless ``goal_walkable``. ``blocked`` holds (tile, direction) edges learned in
        play, ``avoid`` tiles never entered (NPCs, event triggers)."""
        goal_set = set(goals)
        if not goal_set:
            return None
        if start in goal_set:
            return []
        blocked = blocked or set()
        avoid = avoid or set()
        queue: deque[Tile] = deque([start])
        prev: dict[Tile, tuple[Tile, str]] = {}
        seen = {start}
        while queue and len(seen) < limit:
            tile = queue.popleft()
            for d in DIRS:
                if (tile, d) in blocked:
                    continue
                dx, dz = DELTA[d]
                nxt = (tile[0] + dx, tile[1] + dz)
                if nxt in seen:
                    continue
                if nxt in goal_set and not goal_walkable and nxt not in avoid:
                    prev[nxt] = (tile, d)
                    return self._unwind(prev, start, nxt)
                if nxt in avoid or not self.walkable(zone, *nxt):
                    ledge = LEDGE.get(self.behaviour(zone, *nxt))
                    if ledge != d:
                        continue
                    nxt = (nxt[0] + dx, nxt[1] + dz)  # jump over the ledge
                    if nxt in seen or not self.walkable(zone, *nxt):
                        continue
                seen.add(nxt)
                prev[nxt] = (tile, d)
                if nxt in goal_set:
                    return self._unwind(prev, start, nxt)
                queue.append(nxt)
        return None

    @staticmethod
    def _unwind(prev: dict[Tile, tuple[Tile, str]], start: Tile, end: Tile) -> list[str]:
        out: list[str] = []
        node = end
        while node != start:
            node, d = prev[node]
            out.append(d)
        return out[::-1]

    def exits_to(self, zone: int, dest: int) -> list[Tile]:
        """Tiles of ``zone`` that lead to ``dest``: its warps to ``dest`` plus, outdoors, walkable tiles of the
        overworld zone ``dest`` (seamless borders)."""
        tiles = [(w.x, w.z) for w in self.events(zone).warps if w.dest == dest]
        if self.outdoor(zone) and self.outdoor(dest):
            g = self.grid(zone)
            for cx, cz in self.zone_cells(dest):
                block = g[cz * 32:(cz + 1) * 32, cx * 32:(cx + 1) * 32]
                zs, xs = np.nonzero((block & COLLISION) == 0)
                tiles += [(cx * 32 + int(x), cz * 32 + int(z)) for z, x in zip(zs, xs)]
        return tiles

    def neighbours(self, zone: int) -> set[int]:
        """Zones reachable from ``zone`` in one hop (warps and, outdoors, adjacent overworld cells)."""
        out = {w.dest for w in self.events(zone).warps}
        if self.outdoor(zone):
            w, h = self.ow_size
            for cx, cz in self.zone_cells(zone):
                for dx, dz in DELTA.values():
                    x, z = cx + dx, cz + dz
                    if 0 <= x < w and 0 <= z < h:
                        out.add(self.ow_headers[z * w + x])
        out.discard(zone)
        out.discard(0)
        return out

    def route(self, start: int, goal: int, limit: int = 4000) -> list[int] | None:
        """Zone-level BFS (warps + overworld adjacency)."""
        if start == goal:
            return [start]
        prev: dict[int, int] = {}
        queue = deque([start])
        seen = {start}
        while queue and len(seen) < limit:
            z = queue.popleft()
            for n in sorted(self.neighbours(z)):
                if n in seen or n >= len(self.names):
                    continue
                seen.add(n)
                prev[n] = z
                if n == goal:
                    out = [n]
                    while out[-1] != start:
                        out.append(prev[out[-1]])
                    return out[::-1]
                queue.append(n)
        return None


@lru_cache(maxsize=2)
def load_world(game: str = "platino") -> World:
    from ares_u.gal.games import GAMES

    return World(GAMES[game].rom.read_bytes(), game)
