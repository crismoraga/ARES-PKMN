"""World memory and navigation of the universal agent (game-agnostic).

``World`` remembers, per map, what the agent has seen and done: visited cells, warps and edge
connections (with the destination learned when crossing them), NPCs talked to, items, signs, grass,
cells that turned out to be blocked, and how much story progress happened there. ``bfs`` plans
inside one map on the adapter's walkability grid (ledges are one-way jumps, warp cells are only
entered on purpose); ``World.route`` plans across maps over the transitions learned so far.
"""
from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .model import (DELTAS, DIRECTIONS, GRASS, LEDGE_DIRECTION, OPPOSITE, WARP_CELL, Direction, MapInfo, MapKey,
                    Npc)

Cell = tuple[int, int]
PASSABLE = frozenset({1, 4})          # FLOOR, GRASS: cells a path may cross
FOG_RANGE_X, FOG_RANGE_Y = 4, 3       # an unlisted npc this close to the player is really gone
FOG_TTL = 300                         # ticks a remembered npc keeps blocking its cell without being seen again
EDGE_DIRS: dict[Direction, str] ={"up": "north", "down": "south", "left": "west", "right": "east"}


@dataclass
class Target:
    """Something worth walking to. ``goals`` maps a stand cell to the direction to press there
    (face + A when ``interact``; walk in that direction otherwise; ``None`` = just arrive)."""

    key: tuple[Any, ...]
    kind: str
    value: float
    goals: dict[Cell, Direction | None]
    interact: bool = False
    label: str = ""
    npc: int | None = None
    via: tuple[Any, ...] | None = None    # route targets: key of the first transition to take

    def describe(self) -> str:
        return self.label or f"{self.kind} {self.key[1:]}"


@dataclass
class MapMemory:
    key: MapKey
    name: str = ""
    width: int = 0
    height: int = 0
    visits: int = 0
    outdoor: bool = False
    visited: set[Cell] = field(default_factory=set)
    walkable: int = 0
    warps: dict[Cell, MapKey | None] = field(default_factory=dict)
    warps_used: dict[Cell, MapKey] = field(default_factory=dict)
    warp_idx: dict[Cell, int] = field(default_factory=dict)    # warp cell -> index of the destination warp it lands on
    connections: dict[str, MapKey] = field(default_factory=dict)
    connections_used: dict[str, MapKey] = field(default_factory=dict)
    npcs: dict[int, tuple[int, int, int, bool]] = field(default_factory=dict)
    talked: dict[int, int] = field(default_factory=dict)       # npc -> progress counter when last talked
    talk_gain: dict[int, float] = field(default_factory=dict)  # progress that followed talking to it
    signs: set[Cell] = field(default_factory=set)
    signs_read: set[Cell] = field(default_factory=set)
    grass: set[Cell] = field(default_factory=set)
    story: float = 0.0
    blocked: dict[Cell, int] = field(default_factory=dict)     # cell -> tick until which it is avoided
    arrivals: dict[str, Cell] = field(default_factory=dict)    # how we entered -> where we stood
    crossings: dict[str, set[Cell]] = field(default_factory=dict)  # edge direction -> cells that crossed
    counter_npcs: set[int] = field(default_factory=set)        # npcs served across a counter (clerk, nurse)
    heal_probed: dict[int, int] = field(default_factory=dict)  # npc -> tick of the last 'can you heal?' talk
    fog_npcs: dict[int, Cell] = field(default_factory=dict)    # standing npcs last seen (out of the object list now)
    fog_seen: dict[int, int] = field(default_factory=dict)     # npc -> tick it was last seen standing there
    moves: dict[int, int] = field(default_factory=dict)        # npc -> times seen at a different cell than before

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "visits": self.visits, "visited": len(self.visited),
                "walkable": self.walkable, "warps": len(self.warps), "warps_used": len(self.warps_used),
                "talked": len(self.talked), "npcs": len(self.npcs), "story": round(self.story, 2)}


def bfs(info: MapInfo, start: Cell, blocked: set[Cell], goals: set[Cell] | None = None
        ) -> tuple[dict[Cell, int], dict[Cell, tuple[Cell, Direction]]]:
    """Distances (in walk actions) and parents from ``start``.

    A path crosses FLOOR/GRASS cells; it may end on any cell in ``goals`` (warp cells, NPC-adjacent
    cells) and jumps a ledge only in the ledge's direction (landing one cell further).
    """
    goals = goals or set()
    dist: dict[Cell, int] = {start: 0}
    parent: dict[Cell, tuple[Cell, Direction]] = {}
    queue: deque[Cell] = deque([start])
    grid = info.grid
    width, height = info.width, info.height
    while queue:
        cell = queue.popleft()
        if cell != start and cell in goals and int(grid[cell[1], cell[0]]) == WARP_CELL:
            continue  # never walk through a warp: stepping on it would teleport
        cx, cy = cell
        for direction in DIRECTIONS:
            dx, dy = DELTAS[direction]
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            klass = int(grid[ny, nx])
            target = (nx, ny)
            if klass in LEDGE_DIRECTION:
                ledge = LEDGE_DIRECTION[klass]
                if ledge != direction:
                    # Gen 2: a hop tile is an ordinary cell for sideways moves (never against the hop).
                    if not info.ledge_sideways or direction == OPPOSITE[ledge]:
                        continue
                else:
                    target = (nx + dx, ny + dy)
                    if not (0 <= target[0] < width and 0 <= target[1] < height):
                        continue
                    if int(grid[target[1], target[0]]) not in PASSABLE:
                        continue
            elif klass not in PASSABLE and target not in goals:
                continue
            if target in blocked or target in dist:
                continue
            dist[target] = dist[cell] + 1
            parent[target] = (cell, direction)
            queue.append(target)
    return dist, parent


def blocking_npc(info: MapInfo, start: Cell, blocked: set[Cell], npc_cells: dict[Cell, int],
                 goals: set[Cell]) -> int | None:
    """Index of the NPC to deal with first when only NPCs keep the player from ``goals``.

    ``blocked`` holds the walls/avoided cells, ``npc_cells`` maps the cells of standing NPCs to their
    object index (a negative index = remembered ghost, nothing to talk to). None when ``goals`` are
    reachable around the NPCs already, or unreachable even without them. Otherwise the first NPC met
    on the shortest NPC-free path from ``start`` (a column of trainers in a one-wide corridor is
    cleared from the near end)."""
    if not goals:
        return None
    walls = blocked - {start}
    with_npcs, _ = bfs(info, start, walls | (set(npc_cells) - {start}), goals)
    if any(g in with_npcs for g in goals):
        return None
    dist, parent = bfs(info, start, walls, goals)
    reach = [(dist[g], g) for g in goals if g in dist]
    if not reach:
        return None
    cell = min(reach)[1]
    first: int | None = None
    while cell != start:
        if cell in npc_cells:
            first = npc_cells[cell]  # keep walking back: the one nearest to the start wins
        cell = parent[cell][0]
    return first if first is not None and first >= 0 else None


def first_step(parent: dict[Cell, tuple[Cell, Direction]], start: Cell, goal: Cell) -> Direction | None:
    if goal == start:
        return None
    cell = goal
    direction: Direction | None = None
    guard = 0
    while cell != start and guard < 10000:
        previous, direction = parent[cell]
        cell = previous
        guard += 1
    return direction


def path_to(parent: dict[Cell, tuple[Cell, Direction]], start: Cell, goal: Cell) -> list[Direction]:
    steps: list[Direction] = []
    cell = goal
    while cell != start:
        previous, direction = parent[cell]
        steps.append(direction)
        cell = previous
    return steps[::-1]


def interaction_cells(info: MapInfo, x: int, y: int, counters: bool = True) -> dict[Cell, Direction]:
    """Cells from which the object at (x, y) can be talked to, with the direction to face.

    Adjacent cells, plus cells two steps away across a counter (shop clerks, nurses)."""
    out: dict[Cell, Direction] = {}
    for direction in DIRECTIONS:
        dx, dy = DELTAS[direction]
        stand = (x - dx, y - dy)
        if info.inside(*stand) and info.cell(*stand) in PASSABLE:
            out[stand] = direction
        if counters:
            middle = (x - dx, y - dy)
            far = (x - 2 * dx, y - 2 * dy)
            if info.inside(*far) and info.cell(*middle) == 10 and info.cell(*far) in PASSABLE:
                out[far] = direction
    return out


def edge_cells(info: MapInfo, direction: Direction) -> list[Cell]:
    if direction == "up":
        cells = [(x, 0) for x in range(info.width)]
    elif direction == "down":
        cells = [(x, info.height - 1) for x in range(info.width)]
    elif direction == "left":
        cells = [(0, y) for y in range(info.height)]
    else:
        cells = [(info.width - 1, y) for y in range(info.height)]
    return [cell for cell in cells if info.cell(*cell) in PASSABLE]


class World:
    """Per-map memory plus the transition graph learned by walking around."""

    def __init__(self) -> None:
        self.maps: dict[MapKey, MapMemory] = {}
        self.tick = 0
        # (map, entry, exit) -> [times reachable, times unreachable] from where we entered: maps
        # split in disconnected parts (Gen 1 Route 2 around Viridian Forest) are learned this way.
        self.links: dict[tuple[MapKey, str, tuple[str, Any]], list[int]] = {}

    def mem(self, key: MapKey) -> MapMemory:
        memory = self.maps.get(key)
        if memory is None:
            memory = self.maps[key] = MapMemory(key=key)
        return memory

    @property
    def visited_maps(self) -> list[MapKey]:
        return [key for key, memory in self.maps.items() if memory.visits > 0]

    def observe(self, info: MapInfo, npcs: list[Npc], x: int, y: int) -> MapMemory:
        memory = self.mem(info.key)
        if memory.width != info.width or memory.height != info.height:
            # Also when the size differs from what was stored: the first look at a map can still show the
            # previous map's header (Mt. Moon 1F kept Route 4's 90x18 and its exits, at y=35, were then
            # never recognised as warps: the way out of the cave was never learned).
            memory.name, memory.width, memory.height, memory.outdoor = info.name, info.width, info.height, info.outdoor
            memory.walkable = int(((info.grid == 1) | (info.grid == GRASS)).sum())
            memory.grass = {(int(cx), int(cy)) for cy, cx in zip(*(info.grid == GRASS).nonzero())}
        memory.visited.add((x, y))
        # Rebuilt every time: right after a warp the RAM may still hold the previous map's list.
        memory.warps = {(w.x, w.y): memory.warps_used.get((w.x, w.y), w.dest_map) for w in info.warps}
        memory.warp_idx = {(w.x, w.y): w.dest_index for w in info.warps}
        memory.connections = {c.direction: c.dest_map for c in info.connections}
        memory.signs.update(info.signs)
        before = {index: (v[0], v[1]) for index, v in memory.npcs.items()}
        moves = getattr(memory, "moves", None)
        if moves is None:
            moves = memory.moves = {}  # memory pickled before this field existed
        for npc in npcs:
            if before.get(npc.index, (npc.x, npc.y)) != (npc.x, npc.y):
                moves[npc.index] = moves.get(npc.index, 0) + 1
            memory.npcs[npc.index] = (npc.x, npc.y, npc.sprite, npc.is_item)
        self.remember_static_npcs(memory, npcs, x, y, self.tick, before)
        return memory

    @staticmethod
    def remember_static_npcs(memory: MapMemory, npcs: list[Npc], x: int, y: int, tick: int = 0,
                             before: dict[int, Cell] | None = None) -> None:
        """Keep the cells of standing NPCs that scrolled out of the object list.

        Gen 2 only keeps the objects near the camera alive: an attendant guarding a door 8 cells away
        vanishes from the list when the player steps back, the door looks open again and the agent
        walks toward it, sees the attendant, turns away... forever. A standing NPC is remembered until
        its cell is close enough to the player to be on screen without the NPC being listed."""
        fog: dict[int, Cell] | None = getattr(memory, "fog_npcs", None)
        if fog is None:
            fog = memory.fog_npcs = {}  # memory pickled before this field existed
        seen: dict[int, int] | None = getattr(memory, "fog_seen", None)
        if seen is None:
            seen = memory.fog_seen = {}
        listed = set()
        for npc in npcs:
            listed.add(npc.index)
            # A trainer walking up to the player is 'standing' by its movement type: a position that
            # changed since the last look means it is walking, and the cells it crosses are no obstacle
            # (those ghosts closed the one-wide Route 30 corridor from afar).
            walking = npc.moving or (before is not None and before.get(npc.index, (npc.x, npc.y)) != (npc.x, npc.y))
            if walking:
                fog.pop(npc.index, None)
            else:
                fog[npc.index] = (npc.x, npc.y)
                seen[npc.index] = tick
        for index, (nx, ny) in list(fog.items()):
            if index not in listed and abs(nx - x) <= FOG_RANGE_X and abs(ny - y) <= FOG_RANGE_Y:
                del fog[index]  # in plain sight and gone: it moved away

    def wanderers(self, key: MapKey) -> set[int]:
        """Npcs seen at different cells more than once: they walk around, so the cell one stands on now
        is no lasting obstacle (a youngster pacing in front of Route 30's one-wide corridor made the
        way north 'unreachable' every other tick, and the planner gave up on it)."""
        return {index for index, count in (getattr(self.mem(key), "moves", None) or {}).items() if count >= 2}

    def fogged_npc_cells(self, key: MapKey, npcs: list[Npc]) -> set[Cell]:
        """Cells of remembered standing NPCs that are not in the current object list."""
        memory = self.mem(key)
        fog: dict[int, Cell] = getattr(memory, "fog_npcs", None) or {}
        seen: dict[int, int] = getattr(memory, "fog_seen", None) or {}
        listed = {npc.index for npc in npcs}
        return {cell for index, cell in fog.items()
                if index not in listed and self.tick - seen.get(index, self.tick) <= FOG_TTL}

    def record_warp(self, src: MapKey, cell: Cell, dest: MapKey, arrival: Cell) -> None:
        memory = self.mem(src)
        memory.warps_used[cell] = dest
        memory.warps[cell] = dest
        self.mem(dest).arrivals[f"warp:{src[0]}.{src[1]}"] = arrival

    def record_connection(self, src: MapKey, direction: str, dest: MapKey, arrival: Cell,
                          departure: Cell | None = None) -> None:
        memory = self.mem(src)
        memory.connections_used[direction] = dest
        memory.connections[direction] = dest
        if departure is not None:
            memory.crossings.setdefault(direction, set()).add(departure)
        dest_memory = self.mem(dest)
        dest_memory.arrivals[f"conn:{src[0]}.{src[1]}"] = arrival
        back = OPPOSITE[direction]  # type: ignore[index]
        dest_memory.crossings.setdefault(back, set()).add(arrival)

    def crossing_goals(self, info: MapInfo, direction: Direction) -> list[Cell]:
        """Edge cells to leave through ``direction``: the ones known to work, else every open one."""
        known = [c for c in self.mem(info.key).crossings.get(direction, set()) if info.inside(*c)]
        return known or edge_cells(info, direction)

    def blocked_cells(self, key: MapKey) -> set[Cell]:
        memory = self.mem(key)
        return {cell for cell, until in memory.blocked.items() if until > self.tick}

    def edges(self, key: MapKey) -> list[tuple[MapKey, tuple[str, Any]]]:
        """Known transitions out of ``key``: (destination, ("warp", cell) | ("conn", direction))."""
        memory = self.maps.get(key)
        if memory is None:
            return []
        out: list[tuple[MapKey, tuple[str, Any]]] = []
        for cell, dest in memory.warps.items():
            if dest is not None:
                out.append((dest, ("warp", cell)))
        for direction, dest in memory.connections.items():
            out.append((dest, ("conn", direction)))
        return out

    def entry_id(self, kind: str, src: MapKey, data: Any) -> str:
        """How a map was entered. A warp is identified by the destination warp it lands on (two door
        cells of one doorway share it, the ladders of one map do not): the ladders of Mt. Moon 1F/B2F lead
        to different sections of B1F, and an entry per source MAP mixed the sections up and taught that
        the exit to Route 4 east was never reachable."""
        if kind == "warp" and isinstance(data, tuple) and len(data) == 2:
            memory = self.maps.get(src)
            index = (getattr(memory, "warp_idx", None) or {}).get(data) if memory is not None else None
            if index is not None:
                return f"warp:{src[0]}.{src[1]}#{index}"
            return f"warp:{src[0]}.{src[1]}@{data[0]},{data[1]}"
        return f"{kind}:{src[0]}.{src[1]}"

    def note_link(self, key: MapKey, entry: str | None, via: tuple[str, Any], reachable: bool) -> None:
        """Record whether exit ``via`` of ``key`` could be reached after entering through ``entry``."""
        if entry is None:
            return
        if not hasattr(self, "links"):
            self.links = {}  # memory pickled before links existed
        counts = self.links.setdefault((key, entry, via), [0, 0])
        counts[0 if reachable else 1] += 1

    def link_blocked(self, key: MapKey, entry: str | None, via: tuple[str, Any]) -> bool:
        if entry is None:
            return False
        counts = getattr(self, "links", {}).get((key, entry, via))
        # Never (or almost never) reachable from here: one lucky success among dozens of failures (an
        # attendant that stepped aside once) must not keep a Pokemon Center 2F door in the plan forever.
        if counts is None:
            return False
        if counts[0] == 0 and counts[1] >= 2:
            return True  # twice walled off and never reachable: the far section of a split map
        return bool(counts[1] >= 3 and counts[1] > 5 * counts[0])

    def route(self, start: MapKey, hop_cost: float = 25.0, entry: str | None = None,
              skip: "set[tuple[str, Any]] | None" = None, closed: "set[tuple[str, Any]] | None" = None,
              shut: "set[tuple[Any, ...]] | None" = None
              ) -> dict[MapKey, tuple[float, tuple[str, Any] | None]]:
        """Dijkstra over (map, entry): cost to reach every known map and the first transition to take.

        The state includes how a map was entered, so an exit never seen reachable from that entry
        (a split map) is not used to plan through it. ``skip`` holds exits of ``start`` that no path
        reaches from where the player stands and ``closed`` exits of ``start`` that are tabu or locked
        by a guard (closed from any side, also when the route comes back to ``start`` later): routes go
        through the other exits instead of being dropped with the one first hop Dijkstra happened to
        prefer (the Viridian Forest gate has two north door cells and only one of them opens).
        ``shut`` holds exits of ANY map, as ``(kind, map, data)``, that are closed for the current badge
        count (guard locks, persistent blockers): no route crosses them, so a destination reachable only
        through a closed exit (Route 37 behind the Sudowoodo of Route 36) is not offered at all."""
        out: dict[MapKey, tuple[float, tuple[str, Any] | None]] = {start: (0.0, None)}
        best: dict[tuple[MapKey, str | None], float] = {(start, entry): 0.0}
        heap: list[tuple[float, int, MapKey, str | None, tuple[str, Any] | None]] = [(0.0, 0, start, entry, None)]
        counter = 0
        while heap:
            cost, _, key, ent, first = heapq.heappop(heap)
            if cost > best.get((key, ent), float("inf")):
                continue
            for dest, via in self.edges(key):
                if self.link_blocked(key, ent, via):
                    continue
                if key == start and ((skip and first is None and via in skip) or (closed and via in closed)):
                    continue
                if shut and (via[0], key, via[1]) in shut:
                    continue
                new_entry = self.entry_id(via[0], key, via[1])
                new_cost = cost + hop_cost
                hop = first if first is not None else via
                if new_cost < best.get((dest, new_entry), float("inf")):
                    counter += 1
                    best[(dest, new_entry)] = new_cost
                    if new_cost < out.get(dest, (float("inf"), None))[0]:
                        out[dest] = (new_cost, hop)
                    heapq.heappush(heap, (new_cost, counter, dest, new_entry, hop))
        return out

    def summary(self) -> dict[str, Any]:
        return {f"{key[0]}.{key[1]}": memory.to_json() for key, memory in self.maps.items() if memory.visits}


def opposite(direction: Direction) -> Direction:
    return OPPOSITE[direction]
