"""Gen 4 play loop: Platino from the Turtwig savestate with the battle brain and RAM-driven exploration.

Perception is RAM first (:class:`ares_u.gen4.adapter.Gen4Adapter`): Location {map, x, z}, party, badges, the
battle pointer ``[0x02101FE8]`` and the ``BattleMon`` structs. Two cheap screen cues complete it: the
top-screen text box (white panel at the bottom of the top screen) and whether the battle touch screen shows
a menu (differs from the idle battle bottom screen ``artifacts/gen4/battle_bottom_idle.png``).

Overworld policy (``Explorer``): a per-map tile graph built from Location changes; step to the least visited
neighbour, BFS to the nearest frontier tile when the neighbourhood is exhausted, mark edges blocked when a
step does not move the player, record warps when the map id changes. Anti-stuck: a stall counter triggers a
random burst + B presses. Text boxes are advanced with A (B after many presses, to leave yes/no loops).

Battles: the brain (``ares_u.brain.BattleBrain``) picks a move/run from the ``BattleView``; the choice is
entered on the touch screen (FIGHT -> move slot, or RUN). Wins/losses come from the BattleMon HP at the end.

    python -m ares_u.gen4.play --minutes 30            # publishes artifacts/live/universal-platino
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ares_u.gen4.adapter import BattleState, Gen4Adapter, mon_view_from_party, species_info
from ares_u.gen4.driver import Driver, make_nds_bridge

ROOT = Path(__file__).resolve().parents[2]
STORY = ROOT / "artifacts" / "gen4" / "story" / "platino"
IDLE_BOTTOM = ROOT / "artifacts" / "gen4" / "battle_bottom_idle.png"
BATTLE_PTR = {"platino": 0x02101FE8}
RUN_ID = "universal-platino"
DIRS = ("up", "down", "left", "right")
DELTA = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
# Touch-screen coordinates of the Platino battle UI (bottom screen pixels).
FIGHT_XY, RUN_XY = (128, 90), (128, 172)
MOVE_XY = ((64, 55), (192, 55), (64, 115), (192, 115))
# Zone ids (map headers). Verified ids are marked; the rest follow the pokeplatinum header order.
MAP_NAMES = {411: "Twinleaf Town", 412: "Barry's house 1F", 413: "Barry's house 2F", 414: "Player house 1F",
             415: "Player bedroom", 416: "Twinleaf house", 342: "Route 201", 334: "Verity Lakefront",
             335: "Lake Verity", 418: "Sandgem Town", 343: "Route 202", 3: "Jubilife City"}
VERIFIED_MAPS = {411, 412, 413, 414, 415, 416, 342, 334}
GOAL_MAPS = {418: "Sandgem Town reached", 343: "Route 202 reached", 3: "Jubilife City reached"}


def textbox_visible(top: NDArray[np.uint8]) -> bool:
    """White dialog panel at the bottom of the top screen (calibrated: dialog 0.91-0.96, field 0.0)."""
    region = top[156:178, 16:232]
    return bool((region > 200).all(-1).mean() > 0.6)


def menu_visible(bottom: NDArray[np.uint8], idle: NDArray[np.uint8]) -> bool:
    return bool(np.abs(bottom.astype(np.int16) - idle.astype(np.int16)).mean() > 25)


def main_menu_visible(bottom: NDArray[np.uint8]) -> bool:
    """The battle command menu: the big red FIGHT button fills the centre (calibrated 0.87 vs 0.0 for the
    move list and the idle screen)."""
    r = bottom[50:130, 40:216].astype(np.int16)
    return bool(((r[..., 0] > 170) & (r[..., 1] < 110) & (r[..., 2] < 110)).mean() > 0.5)


def move_menu_visible(bottom: NDArray[np.uint8], idle: NDArray[np.uint8]) -> bool:
    return menu_visible(bottom, idle) and not main_menu_visible(bottom)


Tile = tuple[int, int, int]  # map, x, z


@dataclass
class Explorer:
    rng: random.Random = field(default_factory=lambda: random.Random(4))
    visits: dict[Tile, int] = field(default_factory=dict)
    blocked: set[tuple[Tile, str]] = field(default_factory=set)
    edges: dict[Tile, dict[str, Tile]] = field(default_factory=dict)
    warps: set[tuple[Tile, Tile]] = field(default_factory=set)
    momentum: str = "up"

    def see(self, tile: Tile) -> None:
        self.visits[tile] = self.visits.get(tile, 0) + 1

    def result(self, before: Tile, direction: str, after: Tile) -> None:
        if after == before:
            self.blocked.add((before, direction))
        elif after[0] != before[0]:
            self.warps.add((before, after))
            self.edges.setdefault(before, {})[direction] = after
        else:
            self.edges.setdefault(before, {})[direction] = after

    def _target(self, tile: Tile, d: str) -> Tile:
        dx, dz = DELTA[d]
        return tile[0], tile[1] + dx, tile[2] + dz

    def choose(self, tile: Tile) -> str:
        options = [d for d in DIRS if (tile, d) not in self.blocked]
        if not options:
            return self.rng.choice(DIRS)
        fresh = [d for d in options if self._target(tile, d) not in self.visits]
        if fresh:
            self.momentum = self.momentum if self.momentum in fresh else self.rng.choice(fresh)
            return self.momentum
        path = self.path_to_frontier(tile) or self.path_to_warp(tile)
        if path:
            return path[0]
        least = min(self.visits.get(self._target(tile, d), 0) for d in options)
        return self.rng.choice([d for d in options if self.visits.get(self._target(tile, d), 0) == least])

    def path_to_warp(self, start: Tile, limit: int = 4000) -> list[str]:
        """BFS to the known warp whose destination map was visited least (leave an exhausted map)."""
        dest_visits: dict[int, int] = {}
        for tile, n in self.visits.items():
            dest_visits[tile[0]] = dest_visits.get(tile[0], 0) + n
        queue: deque[tuple[Tile, list[str]]] = deque([(start, [])])
        seen = {start}
        best: tuple[int, list[str]] | None = None
        while queue and len(seen) < limit:
            tile, path = queue.popleft()
            for d, nxt in self.edges.get(tile, {}).items():
                if nxt[0] != start[0]:
                    score = dest_visits.get(nxt[0], 0) + len(path)
                    if best is None or score < best[0]:
                        best = (score, path + [d])
                elif nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, path + [d]))
        if best is None:
            return []
        if best[1] and self.rng.random() < 0.15:  # keep some randomness between equal exits
            return [self.rng.choice(DIRS)]
        return best[1]

    def path_to_frontier(self, start: Tile, limit: int = 4000) -> list[str]:
        """BFS over known moves to the nearest tile with an untried, unblocked neighbour."""
        queue: deque[tuple[Tile, list[str]]] = deque([(start, [])])
        seen = {start}
        while queue and len(seen) < limit:
            tile, path = queue.popleft()
            known = self.edges.get(tile, {})
            if path and any((tile, d) not in self.blocked and d not in known
                            and self._target(tile, d) not in self.visits for d in DIRS):
                return path
            for d, nxt in self.edges.get(tile, {}).items():
                if nxt[0] == start[0] and nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, path + [d]))
        return []


@dataclass
class Stats:
    battles: int = 0
    wins: int = 0
    losses: int = 0
    fled: int = 0
    stalls: int = 0
    recoveries: int = 0
    dialogs: int = 0
    steps: int = 0
    turns: int = 0


class CountingDriver(Driver):
    frames = 0

    def run(self, frames: int, keys: int = 0) -> None:
        super().run(frames, keys)
        self.frames += frames


class Gen4Player:
    def __init__(self, bridge: Any, game: str = "platino", brain: Any | None = None, publish: bool = True,
                 seed: int = 4) -> None:
        from PIL import Image

        self.game, self.publish_live = game, publish
        self.drv = CountingDriver(bridge, game)
        self.adapter = Gen4Adapter(bridge, game)
        self.idle = np.asarray(Image.open(IDLE_BOTTOM).convert("RGB"))
        self.explorer = Explorer(rng=random.Random(seed))
        self.stats = Stats()
        self.brain = brain
        self.events: list[str] = []
        self.milestones: list[str] = []
        self.maps: set[int] = set()
        self.battle_info: dict[str, Any] | None = None
        self.started = time.time()
        self.last_new_tile = 0
        self.battle_log: list[dict[str, Any]] = []
        self.in_dialog = False
        self.last_move: tuple[Tile, str] | None = None

    # ------------------------------------------------------------------ helpers
    def event(self, text: str) -> None:
        self.events = (self.events + [text])[-20:]

    def tile(self) -> Tile:
        p = self.adapter.player()
        return p.map_id, p.x, p.z

    def in_battle(self) -> bool:
        return self.adapter.u32(BATTLE_PTR[self.game]) != 0

    def screens(self) -> NDArray[np.uint8]:
        return self.drv.screens()

    def note_map(self, map_id: int) -> None:
        if map_id in self.maps:
            return
        self.maps.add(map_id)
        name = MAP_NAMES.get(map_id, f"map {map_id}")
        self.event(f"new map: {name} ({map_id})")
        if map_id in GOAL_MAPS:
            self.milestones.append(GOAL_MAPS[map_id])
        elif len(self.maps) > 1:
            self.milestones.append(f"visited {name}")

    # ------------------------------------------------------------------ battle
    def battle(self) -> None:
        self.stats.battles += 1
        ptr = self.adapter.u32(BATTLE_PTR[self.game])
        kind_word = self.adapter.u32(ptr)
        state: BattleState | None = None
        last: BattleState | None = None
        turns, idle_loops = 0, 0
        while self.in_battle():
            party = self.adapter.party()
            state = self.adapter.battle(party)
            if state is not None:
                state.is_wild = (kind_word & 1) == 0   # hypothesis: battle-type word, 1 = trainer (rival)
                last = state
            bottom = self.screens()[192:]
            if state is None or not main_menu_visible(bottom):
                idle_loops += 1
                self.drv.run(20)
                if idle_loops % 12 == 0:
                    self.drv.press("b", 6, 12)
                if idle_loops > 600:  # ~4 min without a menu: recovery
                    self.stats.recoveries += 1
                    self.drv.tap(*FIGHT_XY)
                    idle_loops = 0
                continue
            self.drv.run(24)  # let the menu animation finish
            idle_loops = 0
            turns += 1
            view = self.adapter.to_battle_view(state, party, turn=turns)
            kind, index, reason = "move", 0, "fallback"
            if self.brain is not None:
                choice = self.brain.choose(view)
                kind, index, reason = choice.kind, choice.index, choice.reason
            usable = [i for i, m in enumerate(view.me.moves) if m.pp > 0]
            if kind == "run" and view.is_wild:
                self.drv.tap(*RUN_XY)
            else:
                if kind != "move" or index not in usable:
                    index = max(usable, key=lambda i: view.me.moves[i].power) if usable else 0
                self.drv.tap(*FIGHT_XY)
                for _ in range(6):
                    self.drv.run(10)
                    if move_menu_visible(self.screens()[192:], self.idle):
                        break
                self.drv.run(10)
                self.drv.tap(*MOVE_XY[index])
                state.revealed.update(m for m in state.enemy.moves if m)
            move = view.me.moves[index].name if kind != "run" and view.me.moves else kind
            self.battle_info = {"me": f"{view.me.species} L{view.me.level} {view.me.hp}/{view.me.max_hp}",
                                "enemy": f"{view.enemy.species} L{view.enemy.level} {view.enemy.hp}/{view.enemy.max_hp}",
                                "choice": move, "reason": reason}
            self.publish(force=True)
            self.drv.run(60)
        self.stats.turns += turns
        result = "fled"
        if last is not None:
            party = self.adapter.party()
            if last.enemy.hp <= 0:
                result = "win"
            elif not any(m.hp > 0 for m in party):
                result = "loss"
        if result == "win":
            self.stats.wins += 1
        elif result == "loss":
            self.stats.losses += 1
        else:
            self.stats.fled += 1
        enemy = species_info(last.enemy.species)[0] if last else "?"
        self.battle_log.append({"enemy": enemy, "level": last.enemy.level if last else 0, "turns": turns,
                                "result": result, "kind_word": kind_word, "map": self.tile()[0]})
        self.event(f"battle vs {enemy} L{last.enemy.level if last else 0}: {result} in {turns} turns")
        self.battle_info = None

    # ------------------------------------------------------------------ overworld
    def step(self) -> None:
        here = self.tile()
        self.note_map(here[0])
        self.explorer.see(here)
        if self.explorer.visits[here] == 1:
            self.last_new_tile = self.stats.steps
        if textbox_visible(self.screens()[:192]):
            self.stats.dialogs += 1
            self.in_dialog = True
            self.drv.press("a" if self.stats.dialogs % 20 < 16 else "b", 6, 24)
            return
        if self.in_dialog:  # a step that triggered a dialog and pushed us back = event wall
            self.in_dialog = False
            if self.last_move is not None and here == self.last_move[0]:
                self.explorer.blocked.add(self.last_move)
                self.event(f"event wall at {here[1:]} going {self.last_move[1]}")
        if self.stats.steps - self.last_new_tile > 250:  # stall: random burst
            self.stats.stalls += 1
            self.last_new_tile = self.stats.steps
            self.event("stall: random burst")
            for _ in range(12):
                self.drv.press(self.explorer.rng.choice(DIRS), 16, 16)
                self.drv.press("b", 4, 8)
            return
        direction = self.explorer.choose(here)
        self.drv.press(direction, 16, 16)
        after = self.tile()
        if after == here:  # first press may only turn
            self.drv.press(direction, 16, 16)
            after = self.tile()
        if after[0] != here[0]:
            self.drv.run(40)
            after = self.tile()
        self.explorer.result(here, direction, after)
        self.last_move = (here, direction)
        self.stats.steps += 1

    # ------------------------------------------------------------------ live
    _last_pub = 0.0

    def status(self) -> dict[str, Any]:
        elapsed = max(1e-6, time.time() - self.started)
        party = [{"species": v.species, "level": v.level, "hp": v.hp, "max_hp": v.max_hp, "types": list(v.types),
                  "moves": [m.name for m in v.moves]} for v in map(mon_view_from_party, self.adapter.party())]
        m, x, z = self.tile()
        goals = [g for mid, g in GOAL_MAPS.items() if g not in self.milestones]
        return {"kind": "universal", "game": self.game, "generation": 4, "sequence": 4, "platform": "nds",
                "agent": "gen4 RAM adapter + BattleBrain (brain) + frontier explorer", "frames": self.drv.frames,
                "fps": round(self.drv.frames / elapsed, 1), "badges": self.adapter.badges(),
                "milestones": self.milestones, "maps_visited": len(self.maps), "party": party,
                "goal": goals[0] if goals else "explore", "battle": self.battle_info,
                "location": {"map": m, "name": MAP_NAMES.get(m, f"map {m}"), "x": x, "z": z},
                "stats": vars(self.stats) | {"tiles": len(self.explorer.visits), "warps": len(self.explorer.warps)},
                "events": self.events, "started_at": self.started}

    def publish(self, force: bool = False) -> None:
        if not self.publish_live or (not force and time.time() - self._last_pub < 3.0):
            return
        from core.live_status import publish

        self._last_pub = time.time()
        publish(RUN_ID, self.status(), frame=self.screens())

    # ------------------------------------------------------------------ main
    def play(self, seconds: float, save_dir: Path | None = None) -> dict[str, Any]:
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self.in_battle():
                self.battle()
            else:
                self.step()
            self.publish()
            if save_dir is not None and self.stats.steps % 500 == 0 and self.stats.steps:
                (save_dir / "latest.state").write_bytes(self.drv.bridge.save_state())
        self.publish(force=True)
        return self.status() | {"battle_log": self.battle_log}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--state", type=Path, default=STORY / "p42_route.state")
    parser.add_argument("--minutes", type=float, default=30.0)
    parser.add_argument("--brain", default="brain", choices=("brain", "none"))
    parser.add_argument("--no-live", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts" / "gen4" / "play")
    args = parser.parse_args()
    bridge = make_nds_bridge("platino")
    bridge.load_state(args.state.read_bytes())
    brain = None
    if args.brain == "brain":
        from ares_u.brain.brain import BattleBrain

        brain = BattleBrain("brain")
    args.out.mkdir(parents=True, exist_ok=True)
    player = Gen4Player(bridge, "platino", brain=brain, publish=not args.no_live)
    result = player.play(args.minutes * 60, save_dir=args.out)
    (args.out / "result.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print("@@RESULT", json.dumps({k: result[k] for k in ("frames", "maps_visited", "milestones", "stats", "location")},
                                 default=str), flush=True)


if __name__ == "__main__":
    main()
