"""Goal-directed Gen 4 play: ROM world map + story goals + healing + grinding, on top of :mod:`ares_u.gen4.play`.

``StoryPlayer`` replaces the blind frontier walk of ``Gen4Player.step`` with a planner:

1. **needs first** - party HP below 35 % -> route to the nearest visited Pokemon Center (``*PC0101`` zones,
   nurse at (8, 4), counter tile (8, 6)) and talk to the nurse until the party HP is full (verified in RAM);
   lead below the goal's level -> walk the tall grass (behaviour 0x02/0x03 in the land data) of the current or
   previous route to battle wild Pokemon;
2. **story goal** - the first goal zone not yet reached (Sandgem, Route 202, Jubilife, Route 203, Oreburgh,
   Oreburgh Gym); the zone route comes from :meth:`World.route` and the tile path from :meth:`World.path`
   (collision bits from the ROM plus edges learned when a step does not move);
3. **story fallback** - a hop that keeps failing (event trigger pushes us back, path impossible) is
   suspended and the planner visits unvisited buildings nearby (labs, houses, the mine...), which is where
   Gen 4 story flags are set; then it retries the goal.

Anti-stuck: dynamic blocked edges expire, event-trigger tiles are avoided until a new zone is reached, a
random burst fires after 150 steps without a new tile, and every failed move presses A once (talk to the NPC
in the way). Everything shown live is read from RAM (Location, party, battle structs).

    python -m ares_u.gen4.story --minutes 60          # publishes artifacts/live/universal-platino
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ares_u.gen4.play import DIRS, MAP_NAMES, ROOT, STORY, Gen4Player, textbox_visible
from ares_u.gen4.worldmap import DELTA, World, load_world

NURSE_TILE, NURSE_GFX = (8, 6), 26


@dataclass(frozen=True)
class Goal:
    zone: int
    label: str
    min_level: int = 0


PLATINO_GOALS = (Goal(418, "Sandgem Town"), Goal(343, "Route 202"), Goal(3, "Jubilife City", 7),
                 Goal(344, "Route 203", 9), Goal(45, "Oreburgh City", 11), Goal(47, "Oreburgh Gym", 15))
PC_ZONES = {420: 418, 6: 3, 48: 45}  # Pokemon Center -> its town


def zone_label(world: World, zone: int) -> str:
    return MAP_NAMES.get(zone) or (world.names[zone] if 0 <= zone < len(world.names) else f"map {zone}")


class StoryPlayer(Gen4Player):
    def __init__(self, bridge: Any, game: str = "platino", brain: Any | None = None, publish: bool = True,
                 seed: int = 4, goals: tuple[Goal, ...] = PLATINO_GOALS) -> None:
        super().__init__(bridge, game, brain=brain, publish=publish, seed=seed)
        self.world = load_world(game)
        self.goals = goals
        self.reached: set[int] = set()
        self.failed_hops: dict[tuple[int, int], int] = {}   # (zone, next) -> failures
        self.temp_blocked: dict[tuple[tuple[int, int], str], int] = {}  # edge -> expiry step
        self.avoid: set[tuple[int, int, int]] = set()       # (zone, x, z) event trigger tiles
        self.visited_dest: set[int] = set()
        self.side_trip: int | None = None
        self.mode = "start"
        self.heals = 0
        self.dialog_run = 0

    # ------------------------------------------------------------------ knowledge
    def goal(self) -> Goal | None:
        for g in self.goals:
            if g.zone not in self.reached:
                return g
        return None

    def note_map(self, map_id: int) -> None:
        if map_id not in self.maps:
            self.avoid.clear()          # new zone: story state may have changed
            self.failed_hops.clear()
        super().note_map(map_id)
        if map_id not in self.reached and any(g.zone == map_id for g in self.goals):
            self.event(f"goal reached: {zone_label(self.world, map_id)}")
        self.reached.add(map_id)
        if self.side_trip == map_id:
            self.side_trip = None

    def hp_fraction(self) -> float:
        party = [m for m in self.adapter.party() if not m.is_egg]
        total = sum(m.max_hp for m in party)
        return sum(m.hp for m in party) / total if total else 1.0

    def lead_level(self) -> int:
        party = [m for m in self.adapter.party() if not m.is_egg]
        return max((m.level for m in party), default=0)

    def blocked_edges(self, zone: int) -> set[tuple[tuple[int, int], str]]:
        out = {((t[1], t[2]), d) for (t, d) in self.explorer.blocked if t[0] == zone}
        out |= {e for e, until in self.temp_blocked.items() if until > self.stats.steps}
        return out

    # ------------------------------------------------------------------ planning
    def pick_target(self, zone: int) -> tuple[str, int | None]:
        """Returns (mode, target zone) for this step."""
        if self.hp_fraction() < 0.35:
            pcs = [pc for pc, town in PC_ZONES.items() if town in self.reached]
            if zone in PC_ZONES:
                return "heal", zone
            if pcs:
                best = min(pcs, key=lambda pc: len(self.world.route(zone, pc) or range(999)))
                return "to-center", best
        goal = self.goal()
        if goal is None:
            return "explore", None
        if self.lead_level() < goal.min_level:
            return "grind", None
        if self.side_trip is not None:
            return "side-trip", self.side_trip
        return "goal", goal.zone

    def next_hop(self, zone: int, target: int) -> int | None:
        banned = {hop for hop, n in self.failed_hops.items() if n >= 3}
        route = self.world.route(zone, target)
        if route is None or len(route) < 2:
            return None
        return route[1] if (zone, route[1]) not in banned else None

    def choose_side_trip(self, zone: int) -> int | None:
        """Nearest unvisited building / zone reachable from visited zones (story flags live there)."""
        cands: list[tuple[int, int]] = []
        for src in self.reached:
            for w in self.world.events(src).warps:
                if w.dest in self.maps or w.dest in self.visited_dest or w.dest >= len(self.world.names):
                    continue
                route = self.world.route(zone, w.dest)
                if route is not None:
                    cands.append((len(route) + (0 if src == zone else 2), w.dest))
        if not cands:
            return None
        dest = min(cands)[1]
        self.visited_dest.add(dest)
        return dest

    def path_for(self, zone: int, x: int, z: int, mode: str, target: int | None) -> list[str] | None:
        avoid = {(ax, az) for (az0, ax, az) in self.avoid if az0 == zone}
        blocked = self.blocked_edges(zone)
        if mode == "heal":
            return self.world.path(zone, (x, z), [NURSE_TILE], blocked, avoid, goal_walkable=True)
        if mode == "grind":
            grass = self.world.grass_tiles(zone)
            if not grass:
                return None
            if (x, z) in grass:
                options = [d for d in DIRS if (x + DELTA[d][0], z + DELTA[d][1]) in grass]
                return [self.explorer.rng.choice(options)] if options else None
            return self.world.path(zone, (x, z), grass, blocked, avoid, goal_walkable=True)
        if target is None:
            return None
        hop = self.next_hop(zone, target)
        if hop is None:
            return None
        self._hop = (zone, hop)
        goals = self.world.exits_to(zone, hop)
        if (x, z) in goals:  # on a warp tile (lake entrance, cave mouth): walk against the edge
            edge = [d for d, (dx, dz) in DELTA.items() if not self.world.walkable(zone, x + dx, z + dz)]
            return [self.explorer.rng.choice(edge or list(DIRS))]
        return self.world.path(zone, (x, z), goals, blocked, avoid)

    # ------------------------------------------------------------------ actions
    _hop: tuple[int, int] | None = None

    def heal(self) -> None:
        self.drv.press("up", 4, 12)
        for i in range(40):
            self.drv.press("a", 6, 20)
            if self.hp_fraction() >= 0.999 and i > 6 and not textbox_visible(self.screens()[:192]):
                break
        for _ in range(8):
            self.drv.press("b", 6, 16)
        self.heals += 1
        self.event(f"healed at {zone_label(self.world, self.tile()[0])} ({self.hp_fraction():.0%} HP)")

    def walk(self, path: list[str]) -> None:
        here = self.tile()
        d = path[0]
        n = 1
        while n < len(path) and n < 4 and path[n] == d:
            n += 1
        self.drv.press(d, 8 + 16 * n, 4)
        after = self.tile()
        if after == here:
            self.drv.press(d, 16, 4)
            after = self.tile()
        if after[0] != here[0]:
            self.drv.run(40)
            after = self.tile()
        self.last_move = (here, d)
        self.stats.steps += n
        if self.in_battle():
            return
        if after == here and not textbox_visible(self.screens()[:192]):
            self.temp_blocked[((here[1], here[2]), d)] = self.stats.steps + 60
            self.drv.press("a", 6, 20)  # talk to whatever is in the way
        elif after[0] == here[0]:
            self.explorer.result(here, d, after)

    def step(self) -> None:
        here = self.tile()
        zone, x, z = here
        self.note_map(zone)
        self.explorer.see(here)
        if self.explorer.visits[here] == 1:
            self.last_new_tile = self.stats.steps
        if textbox_visible(self.screens()[:192]):
            self.stats.dialogs += 1
            self.dialog_run += 1
            self.in_dialog = True  # A through cutscenes; B only to escape a long yes/no loop
            self.drv.press("b" if self.dialog_run % 40 >= 36 else "a", 6, 24)
            return
        self.dialog_run = 0
        if self.in_dialog:
            self.in_dialog = False
            if self.last_move is not None and here == self.last_move[0]:
                dx, dz = DELTA[self.last_move[1]]
                hit = [t for t in self.world.events(zone).triggers if t.covers(x + dx, z + dz)]
                for t in hit:  # a coordinate trigger that pushed us back: avoid it until the story moves on
                    self.avoid |= {(zone, tx, tz) for tx in range(t.x, t.x + t.w) for tz in range(t.z, t.z + t.h)}
                if hit and self._hop is not None:
                    self.failed_hops[self._hop] = self.failed_hops.get(self._hop, 0) + 3
                if hit:
                    self.event(f"event wall at {(x, z)} going {self.last_move[1]}")
        if self.stats.steps - self.last_new_tile > 150 and self.mode not in ("grind", "heal"):
            self.stats.stalls += 1
            self.last_new_tile = self.stats.steps
            self.event("stall: random burst + side trip")
            self.side_trip = self.choose_side_trip(zone)
            for _ in range(8):
                self.drv.press(self.explorer.rng.choice(DIRS), 16, 8)
            return
        mode, target = self.pick_target(zone)
        if mode == "heal" and (x, z) == NURSE_TILE:
            self.mode = mode
            self.heal()
            return
        self._hop = None
        path = self.path_for(zone, x, z, mode, target)
        if path is None and self._hop is not None:
            self.failed_hops[self._hop] = self.failed_hops.get(self._hop, 0) + 1
        if not path and mode in ("goal", "side-trip"):
            if mode == "goal" and self.side_trip is None:
                self.side_trip = self.choose_side_trip(zone)
                if self.side_trip is not None:
                    self.event(f"goal blocked: side trip to {zone_label(self.world, self.side_trip)}")
            elif mode == "side-trip":
                self.side_trip = None
            path = [self.explorer.choose(here)]
            mode = mode + "/explore"
        if not path:
            path = [self.explorer.choose(here)]
        self.mode = mode
        self.walk(path)

    def status(self) -> dict[str, Any]:
        out = super().status()
        goal = self.goal()
        out["agent"] = "gen4 RAM adapter + BattleBrain + ROM world map planner (warps, collision, story goals)"
        out["goal"] = (f"{goal.label} (lead L{goal.min_level}+)" if goal and goal.min_level else
                       goal.label if goal else "explore")
        out["mode"] = self.mode
        out["location"]["name"] = zone_label(self.world, out["location"]["map"])
        out["stats"] = out["stats"] | {"heals": self.heals, "zones_reached": len(self.reached)}
        out["goals_done"] = [g.label for g in self.goals if g.zone in self.reached]
        return out


def main() -> None:
    from ares_u.gen4.driver import make_nds_bridge

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--state", type=Path, default=STORY / "p42_route.state")
    parser.add_argument("--minutes", type=float, default=60.0)
    parser.add_argument("--no-live", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts" / "gen4" / "story_play")
    args = parser.parse_args()
    bridge = make_nds_bridge("platino")
    bridge.load_state(args.state.read_bytes())
    from ares_u.brain.brain import BattleBrain

    args.out.mkdir(parents=True, exist_ok=True)
    player = StoryPlayer(bridge, "platino", brain=BattleBrain("brain"), publish=not args.no_live)
    deadline = time.time() + args.minutes * 60
    chunk = 300.0
    result: dict[str, Any] = {}
    while time.time() < deadline:
        result = player.play(min(chunk, deadline - time.time()))
        (args.out / "latest.state").write_bytes(bridge.save_state())
        (args.out / "result.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
        print("@@PROGRESS", json.dumps({k: result.get(k) for k in ("frames", "goal", "goals_done", "location")},
                                       default=str), flush=True)
    print("@@RESULT", json.dumps({k: result.get(k) for k in ("frames", "milestones", "stats", "location")},
                                 default=str), flush=True)


if __name__ == "__main__":
    main()
