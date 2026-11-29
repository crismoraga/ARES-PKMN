"""``UniversalAgent``: one game-agnostic player loop for any ``GameAdapter``.

Every tick reads a ``Snapshot`` from the adapter and dispatches on the mode:

* ``battle``    -> battle menus (brain choice translated into menu inputs, verified on screen/RAM),
                   effectiveness messages are turned into type-chart evidence;
* ``menu``      -> yes/no questions answered from the knowledge base (and learned from outcomes),
                   unknown menus closed;
* ``text``      -> dialog advanced when the prompt arrow waits for a button;
* ``naming``    -> the naming keyboard is left with a learned key sequence;
* ``overworld`` -> frontier exploration over an online map graph (unused warps/edges, NPCs not
                   talked to, items, signs, unvisited cells), returning to the Pokemon Center when
                   weak, training in grass after a lost trainer battle, and an anti-stuck escalation
                   (tabu, interact around, random burst, reload of the last good savestate).

All the game knowledge the agent uses is either read through the adapter (RAM, map grid, text) or
stored in the ``KnowledgeBase`` that persists across games.
"""
from __future__ import annotations

import importlib
import json
import pickle
import random
import re
import time
import unicodedata
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .adapter import GameAdapter
from .gates import GateTracker
from .knowledge import KnowledgeBase, words
from .model import DELTAS, DIRECTIONS, Direction, MapInfo, MapKey, MenuInfo, MonInfo, MoveInfo, Npc, Snapshot
from .typechart import textbook_multi
from .world import PASSABLE, Cell, Target, World, bfs, blocking_npc, edge_cells, first_step, interaction_cells

STRONG = {"event": 1.0, "new_map": 1.0, "party": 3.0, "item": 2.0, "badge": 10.0, "win": 0.5, "level": 0.3,
          "heal": 0.2}
STRONG_KINDS = frozenset({"event", "new_map", "party", "item", "badge"})  # gains that count as story progress
PINGPONG_HOPS = 6        # map transitions inspected by the cycle detector
PINGPONG_TICKS = 500     # ...when they all happened within this many ticks
PLAN_TICKS = 2500        # a multi-map trip is abandoned after this many ticks
BACKTRACK_TICKS = 400    # right after entering a map, going straight back...
BACKTRACK_FACTOR = 0.25  # ...is discounted (border oscillation)
PLAN_BONUS = 3.0         # score multiplier of the trip's destination in intermediate maps
DEFAULT_STARTER_PREFERENCE = ["water", "grass", "fire"]
GYM_VALUE = 4.0          # pending value of the newest open gym once the team is ready for it
GYM_NPC_VALUE = 3.0      # talking to trainers / the leader inside that gym
GYM_RETALK_TICKS = 800   # a gym trainer already talked to can be challenged again after this
GYM_HEAL_FRACTION = 0.8  # enter a gym only with the team (nearly) healed
GYM_NEAR_COST = 60       # ...when the gym (and a healer) is at most this route cost away (25 per map hop)
FROZEN_WALKS = 8         # blocked walks from one cell (all four directions) = controls held by a script
HEAL_TALK_TICKS = 240    # a Gen 2 nurse needs ~90 ticks of dialog and jingle between 'yes' and the full team
UNBLOCK_RETALKS = 4      # talks to an NPC that is the only blocker of an exit before waiting for it to move
UNBLOCK_WAIT_FRAMES = 360  # then wait this long (scripted movement), talk once more and give up
DETOUR_BOOST = 12.0      # score multiplier of the story-detour destination (independent of the story_return belief)
DETOUR_VALUE = 3.0       # minimum pending value of that destination (it may have nothing 'new' left)
DETOUR_TICKS = 6000      # a story detour is dropped after this many ticks
DETOUR_SWEEP_MAX = 6     # maps a blocker's story sweep visits (nearest untalked work first) before giving up
SWEEP_RADIUS = 75.0      # route cost (3 hops) around the blocked map within which the sweep looks for work
FRESH_TICKS = 700        # a map entered for the first time gets this long before routes elsewhere outbid its own work
FRESH_DAMP = 0.25        # score factor of remote routes while the map just discovered still has work
NPC_SHUT_TICKS = 1000    # an exit a standing NPC walls off is not planned through (from any map) for this long
BLOCKER_REOPENS = 2      # times a story gain may reopen the closures of one blocker (a scene opens the way)
DEAD_MIN_CELLS = 12      # a map must have been walked this far (distinct cells) to count as a dead end
AMNESTY_KEEP = 1500      # tabus with more ticks left than this are lifted by an amnesty (stuck level 3, new badge)
FAIL_TABU_DOUBLINGS = 3  # a failing exit is tabu 3000 * 2^n ticks, n capped here (24000 at most)
UNBLOCK_TABU = 4000      # ticks a blocker that never moved is left alone
BLOCKER_GIVEUPS = 2      # give-ups on the same unmoved blocker (separate visits, same badge count) that close its exits
RUN_FAIL_LIMIT = 2       # failed escapes ("No puedes huir!": Wrap/Mean Look) after which 'run' is not asked again...
RUN_COOLDOWN_TURNS = 8   # ...for this many turns (the trap may wear off), so the fight (or a blackout) can end
LOW_PP_FRACTION = 0.15   # damaging-move PP left below which the team needs a Pokemon Center
PINGPONG_MAPS = 3        # the cycle detector fires for up to this many distinct maps (A<->B, or a hub A with two spokes)
DEAD_ENTRIES = 40        # map entries with no new transition / story gain before a small region is judged a dead end
DEAD_MIN_VISITS = 3      # ...maps entered at least this often in that window are the dead-end cluster
DEAD_MAX_MAPS = 6        # a window spread over more maps than this is a journey, not a cluster
RELEASE_COOLDOWN = 4000  # ticks between two reopenings of guard-locked exits when no target is left
HINT_COOLDOWN = 3000     # ticks between two story detours started by a place named in a push-back dialog
NAME_STOPWORDS = frozenset({"de", "del", "la", "el", "los", "las", "en", "a", "al", "of", "the", "at", "in"})
DEAD_STALLS = 2          # stuck level 3 episodes in one map without gain that make the map a dead end


def fold(text: str) -> str:
    """Lowercase without accents (matching of Spanish text)."""
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))


def skeleton(text: str) -> str:
    """Words without vowels or odd glyphs: dialog text has accents the font maps to junk ('POK?MON')."""
    words = (re.sub(r"[aeiou]|[^a-z0-9]", "", w) for w in fold(text).split() if w not in NAME_STOPWORDS)
    return " ".join(w for w in words if w)


def attack_pp_fraction(party: "tuple[MonInfo, ...] | list[MonInfo]") -> float:
    """PP left on the main attacks of the able team members (1.0 when unknown).

    Main attacks = the damaging moves with at least half the power of the member's strongest one: a spent
    Bite/Water Gun is not made up for by a full Rage (power 20), which used to hide an empty team."""
    left = total = 0
    for mon in party:
        if mon.hp <= 0:
            continue
        damaging = [m for m in mon.moves if m.power > 0 and m.max_pp > 0]
        strongest = max((m.power for m in damaging), default=0)
        for move in damaging:
            if move.power * 2 >= strongest:
                left += move.pp
                total += move.max_pp
    return left / total if total else 1.0


def pp_restored(before: "tuple[MonInfo, ...] | list[MonInfo]", after: "tuple[MonInfo, ...] | list[MonInfo]") -> bool:
    """The damaging-move PP jumped back up (a Pokemon Center visit with full HP: nothing else shows it)."""
    return attack_pp_fraction(after) - attack_pp_fraction(before) > 0.3


class UniversalAgent:
    def __init__(self, adapter: GameAdapter, kb: KnowledgeBase, *, run_id: str, run_dir: Path,
                 sequence: int = 1, publish: bool = True, seed: int = 0, use_brain: bool = True,
                 log: Callable[[str], None] | None = None, kb_save: str = "milestone",
                 use_textbook: bool = True) -> None:
        self.ad = adapter
        self.use_textbook = use_textbook  # False: type knowledge only from what was measured in play (benchmarks)
        self.firsts: dict[str, int] = {}  # frame of the first occurrence of events that are not adapter milestones
        self.kb_save = kb_save  # "milestone" (merge into the shared KB only when a milestone is reached), "always", "never"
        self.kb_saved_milestones = 0
        self.kb = kb
        self.run_id = run_id
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.sequence = sequence
        self.publish_enabled = publish
        self.rng = random.Random(seed)
        self.log_fn = log
        self.world = World()
        self.tick = 0
        self.stats: dict[str, int] = {k: 0 for k in (
            "actions", "battles", "wins", "losses", "ran", "caught", "stalls", "recoveries", "reloads", "heals",
            "talks", "naming_screens", "naming_presses", "menu_probes", "menu_exits", "yesno", "wrong_answers",
            "repeated_questions", "blackouts", "type_obs", "walk_blocked", "random_steps", "warps", "maps",
            # attack-quality counters (judged against the textbook chart, for evaluation only, never for decisions)
            "attack_turns", "se_available", "se_chosen", "nve_chosen", "immune_chosen", "faints")}
        self.events: deque[str] = deque(maxlen=40)
        self.milestones: dict[str, dict[str, Any]] = {}
        self.flags: set[str] = set()
        self.prev: Snapshot | None = None
        self.progress = 0.0
        self.progress_events = 0
        self.progress_tick = 0
        self.weak_tick = 0
        self.target: Target | None = None
        self.target_since = 0
        self.target_dist0 = 0
        self.tabu: dict[tuple[Any, ...], int] = {}
        self.bad_goals: dict[tuple[Any, ...], int] = {}
        self.walk_fail: dict[tuple[MapKey, Cell], int] = {}
        self.push_tries: dict[tuple[Any, ...], int] = {}
        self.lastgood: bytes | None = None
        self.lastgood_tick = 0
        self.save_pending = False
        self.goal = "Comenzar"
        self.last_walk: tuple[MapKey, Cell, Direction, int] | None = None
        self.last_talk: dict[str, Any] | None = None
        self.last_battle_tick = -1
        self.recent_lines: deque[str] = deque(maxlen=12)
        self.screen_sig = b""
        self.static_ticks = 0
        self.entry: str | None = None  # how we entered the current map ("warp:0.1", "conn:0.12")
        self.visit_links: dict[tuple[str, Any], bool] = {}
        self.question: dict[str, Any] | None = None
        self.questions_seen: dict[str, int] = {}
        self.learn_ctx: dict[str, Any] | None = None
        self.declined_starters = 0
        self.naming_tries = 0
        self.naming_seq: list[str] | None = None
        self.battle: dict[str, Any] | None = None
        self.turn_choice: Any = None
        self.pending_probe: dict[str, Any] | None = None
        self.pending_attack: dict[str, Any] | None = None
        self.attack_ctx: dict[str, Any] | None = None
        self.seen_battle_lines: deque[str] = deque(maxlen=8)
        self.train_level = 0
        self.frozen: tuple[Any, int, set[str]] = (None, 0, set())  # (cell, blocked walks there, directions)
        self.edge_waits = 0  # consecutive ticks skipped with the player outside the map (mid-crossing)
        # Gym director: badges are the backbone of every Pokemon game's progression.
        self.gyms_cleared: set[MapKey] = set()         # badge obtained inside that gym
        self.gym_locked: dict[MapKey, int] = {}        # could not enter it with N badges (locked door)
        self.gates = GateTracker()                     # badge-gated maps: a guard pushed us back (until next badge)
        self.cur_badges = 0
        self.gym_need: dict[MapKey, int] = {}          # level to reach before challenging it again
        self.gym_goal: MapKey | None = None            # the gym we are heading to this tick (if ready)
        self.gym_cost: int | None = None               # route cost to it from here
        self.heal_cost: int | None = None              # route cost to the nearest known healer
        self.heal_spots: list[dict[str, Any]] = []
        self.return_mode: dict[str, Any] | None = None
        self.unresolved_quest: list[int] | None = None
        self.fail_count: dict[tuple[Any, ...], int] = {}
        self.plan: dict[str, Any] | None = None
        self.came_from: tuple[MapKey, int] | None = None   # destination of the multi-map trip in progress
        self.transitions: deque[tuple[int, tuple[Any, ...], MapKey, MapKey, int]] = deque(maxlen=32)
        self.stuck_events: list[dict[str, Any]] = []
        self.completed: tuple[str, int] | None = None   # (target kind, tick) awaiting its return
        self.stuck_level = 0
        self.stuck_open: dict[str, Any] | None = None
        self.stuck_log: list[dict[str, Any]] = []
        self.positions: deque[tuple[MapKey, int, int]] = deque(maxlen=240)
        self.use_brain = use_brain
        self.brain: Any = None
        self.brain_name = "type-chart fallback"
        self.brain_loaded = False
        self.start_wall = time.time()
        self.last_publish = 0.0
        self.last_kb_save = time.time()
        self.fps = 0.0
        self._fps_mark = (time.time(), 0)
        self.inherited = self._inherited_summary()
        self.timeline: list[dict[str, Any]] = []
        self.settle_until = 0
        self.target_ticks = 0
        self.unblock: dict[tuple[MapKey, int], dict[str, Any]] = {}   # (map, npc) -> talks/wait state
        self.unreached_exits: list[dict[Cell, Direction | None]] = []  # goals of wanted exits no path reaches
        self.detour: dict[str, Any] | None = None  # story detour after a blocker give-up: {"dest", "since"}
        # (map, npc) -> {"badges", "pos", "giveups", "closed"}: persistent blockers; survives amnesty/reloads
        self.blockers: dict[tuple[MapKey, int], dict[str, Any]] = {}
        self.unreached_keys: dict[tuple[Any, ...], dict[Cell, Direction | None]] = {}  # exit key -> goals
        self.fresh: tuple[MapKey, int] | None = None  # (map, tick until) a map entered for the first time
        self.npc_shut: dict[tuple[Any, ...], int] = {}  # exit (kind, map, data) a standing NPC walls off -> tick seen
        # Dead-end clusters (Ruinas de Alfa: chambers of Unown puzzles): maps whose frontier is worth nothing for the
        # current badge count after many entries without a new transition or story gain. map -> badge count.
        self.dead_maps: dict[MapKey, int] = {}
        self.dead_now: set[MapKey] = set()        # dead maps plus unvisited ones reachable only through them (per tick)
        self.strong_events = 0                    # story gains (event / new map / item / party / badge)
        self.window_mark: tuple[int, int] = (0, 0)  # (strong_events, known transitions) when the entry window began
        self.window_entries: dict[MapKey, int] = {}
        self.stall3: dict[MapKey, int] = {}       # stuck level 3 episodes per map since the last story gain
        self.stall3_mark = 0
        self.hint_tick = -10**9
        self.release_tick = -10**9

    # ================================================================== infrastructure
    def log(self, text: str) -> None:
        stamp = f"[{self.ad.frame_count:>9}] {text}"
        self.events.append(stamp)
        if self.log_fn is not None:
            self.log_fn(stamp)

    def _inherited_summary(self) -> dict[str, Any]:
        kb = self.kb
        return {"games": sorted(kb.games), "type_entries": len(kb.types), "menu_labels": len(kb.menus),
                "dialog_words": len(kb.dialog), "heal_events": kb.healing.get("events", 0),
                "skills": sorted(kb.skills), "target_kinds": sorted(kb.targets)}

    def is_tabu(self, key: tuple[Any, ...]) -> bool:
        until = self.tabu.get(key)
        return until is not None and until > self.tick

    def set_tabu(self, key: tuple[Any, ...], ticks: int) -> None:
        self.tabu[key] = self.tick + ticks

    # ================================================================== main loop
    def run(self, max_frames: int, max_seconds: float = 1e12, checkpoint_every: float = 120.0) -> dict[str, Any]:
        start_frame = self.ad.frame_count
        last_ckpt = time.time()
        while self.ad.frame_count - start_frame < max_frames and time.time() - self.start_wall < max_seconds:
            self.step()
            now = time.time()
            if now - self.last_publish >= 1.0:
                self.publish()
            if now - last_ckpt >= checkpoint_every:
                self.checkpoint()
                last_ckpt = now
        self.checkpoint()
        self.publish()
        return self.report()

    def step(self) -> None:
        frame0 = self.ad.frame_count
        self._step()
        if self.ad.frame_count == frame0:
            self.ad.wait(1)  # every tick consumes at least one frame (no busy loops)

    def _step(self) -> None:
        self.ad.ensure_settled()  # never reason about a map whose data is still being loaded
        snap = self.ad.snapshot()
        memory = self.world.maps.get(snap.map)
        if (snap.mode == "overworld" and memory is not None and memory.width and self.edge_waits < 30
                and not (0 <= snap.x < memory.width and 0 <= snap.y < memory.height)):
            # Gen 2 reports x=255 / y=255 for a few frames while crossing a map connection, before
            # the map id changes: reasoning on it records a fake exit (New Bark "right" -> Route 29).
            self.edge_waits += 1
            self.ad.invalidate()
            self.ad.wait(4)
            return
        self.edge_waits = 0
        self.observe(snap)
        if snap.mode == "battle":
            self.battle_tick(snap)
        elif snap.mode == "naming":
            self.naming_tick(snap)
        elif snap.mode == "menu":
            self.menu_tick(snap)
        elif snap.mode == "text":
            self.text_tick(snap)
        elif snap.joy_locked:
            self.goal = "Escena del juego (esperar)"
            self.ad.wait(8)
        else:
            self.overworld_tick(snap)
        self.prev = snap
        self.tick += 1
        self.world.tick = self.tick
        self.stats["actions"] += 1

    # ================================================================== observation / bookkeeping
    def observe(self, snap: Snapshot) -> None:
        for line in snap.screen.lines:
            last = self.recent_lines[-1] if self.recent_lines else ""
            if line == last or line in list(self.recent_lines)[-3:]:
                continue
            if last and (line.startswith(last) or last.startswith(line)):
                self.recent_lines[-1] = line if len(line) > len(last) else last  # text still being typed
            else:
                self.recent_lines.append(line)
        sig = "|".join(snap.screen.rows).encode("utf-8") if snap.screen.rows else b""
        self.static_ticks = self.static_ticks + 1 if sig == self.screen_sig else 0
        self.screen_sig = sig
        prev = self.prev
        if prev is None:
            memory = self.world.mem(snap.map)
            memory.visits += 1
            self.stats["maps"] = len(self.world.visited_maps)
            self.check_milestones(snap)
            return
        self.cur_badges = snap.badges
        if snap.map != prev.map:
            self.on_map_change(prev, snap)
        self.track_gate(prev, snap)
        if snap.event_flags > prev.event_flags:
            self.gain("event", min(5, snap.event_flags - prev.event_flags), snap,
                      f"Evento de historia (+{snap.event_flags - prev.event_flags} flags)")
        if len(snap.party) > len(prev.party):
            mon = snap.party[-1]
            self.gain("party", 1, snap, f"Nuevo Pokemon: {mon.name} nv{mon.level}")
            if self.battle is not None and self.battle.get("kind") == "wild":
                self.battle["caught"] = True
        prev_items = {item for item, _ in prev.bag}
        new_items = [item for item, _ in snap.bag if item not in prev_items]
        if new_items:
            self.gain("item", len(new_items), snap, f"Objeto nuevo: {', '.join(self.ad.item_name(i) for i in new_items)}")
            picked = self.completed is not None and self.completed[0] == "item" and self.tick - self.completed[1] < 30
            quest = [i for i in new_items if self.ad.is_key_item(i)]
            if quest and not picked and snap.mode != "battle":
                self.start_return_mode(snap, quest)
        if snap.badges > prev.badges:
            for gone in self.gates.unlock_expired(snap.badges):
                self.log(f"Medalla nueva: se reabre la salida {gone[0]} de {self.ad.map_name(gone[1])}")
            self.gain("badge", snap.badges - prev.badges, snap, f"MEDALLA obtenida (total {snap.badges})")
            self.amnesty(f"medalla {snap.badges}")
            self.dead_maps.clear()
            self.window_entries.clear()
            self.stall3.clear()
            self.push_tries.clear()
            self.bad_goals.clear()
            gym = snap.map if self.ad.is_gym(snap.map) else self.gym_goal
            if gym is not None:
                self.gyms_cleared.add(gym)
                self.gym_need.pop(gym, None)
            record = self.kb.skills.setdefault("gym_badge", {"badges": 0, "levels": []})
            record["badges"] = int(record.get("badges", 0)) + snap.badges - prev.badges
            record["levels"] = (list(record.get("levels", [])) + [max(m.level for m in snap.party)])[-20:]
            self.gym_goal = None
        for old, new in zip(prev.party, snap.party):
            if new.species_id == old.species_id and new.level > old.level:
                self.gain("level", 1, snap, f"{new.name} sube a nv{new.level}")
        if (snap.battle is None and prev.battle is None and snap.party and len(snap.party) == len(prev.party)
                and snap.party_hp_fraction >= 0.999 and all(m.hp == m.max_hp for m in snap.party)
                and (prev.party_hp_fraction < 0.98 or pp_restored(prev.party, snap.party))):
            self.on_heal(prev, snap)
        if snap.battle is not None and self.battle is None:
            self.on_battle_start(snap)
        if snap.battle is None and self.battle is not None and snap.mode != "battle":
            self.on_battle_end(prev, snap)
        self.evaluate_question(snap)
        if self.completed is not None and self.tick - self.completed[1] > 60:
            self.kb.learn_target(self.completed[0], 0.0)
            self.completed = None
        self.check_milestones(snap)
        self.positions.append(snap.cell)

    def gain(self, kind: str, amount: float, snap: Snapshot, message: str) -> None:
        weight = STRONG.get(kind, 0.5) * amount
        self.progress += weight
        if kind != "level":
            self.progress_events += 1
        if kind in STRONG_KINDS:
            self.strong_events += 1
        if kind in ("event", "party", "item") and self.detour is not None and self.detour.get("gate_map") is not None:
            self.unlock_scene(self.detour["gate_map"])
            self.detour["gate_map"] = None
            self.detour["sweep"] = False  # the scene played: back to the gate
        self.progress_tick = self.tick
        self.weak_tick = self.tick
        if kind in ("event", "item", "party", "badge"):
            memory = self.world.mem(snap.map)
            memory.story += weight
            if self.last_talk is not None and self.tick - self.last_talk["tick"] < 40:
                talk_mem = self.world.mem(self.last_talk["map"])
                npc = self.last_talk.get("npc")
                if npc is not None:
                    talk_mem.talk_gain[npc] = talk_mem.talk_gain.get(npc, 0.0) + weight
            if self.return_mode is not None and self.tick - self.return_mode["since"] > 5 \
                    and kind in ("event", "badge") and memory.key in self.return_mode["targets"]:
                self.finish_return_mode(True, snap)
        if self.completed is not None and self.tick - self.completed[1] <= 60:
            self.kb.learn_target(self.completed[0], weight)
            self.completed = None
        if self.stuck_open is not None and kind != "level":
            self.stuck_open["resolved_by"] = self.stuck_level
            self.stuck_open["resolved_tick"] = self.tick
            self.stuck_open["resolved_frame"] = self.ad.frame_count
            self.stuck_log.append(self.stuck_open)
            self.stats["recoveries"] += 1
            self.log(f"Atasco resuelto (nivel {self.stuck_level}) por {kind}")
            self.stuck_open = None
            self.stuck_level = 0
        if self.question is not None:
            self.question["progress"] = True
        self.save_pending = True
        self.kb.record_story(self.ad.key, kind, self.ad.frame_count) if kind in ("party", "badge", "item") else None
        self.log(message)

    def on_map_change(self, prev: Snapshot, snap: Snapshot) -> None:
        came = self.came_from[0] if self.came_from is not None else None
        pushed = self.gates.map_changed(snap.map, came, self.tick)
        if pushed is not None:
            self.gate_lock(pushed["exit"], pushed["badges"])
        memory = self.world.mem(snap.map)
        first = memory.visits == 0
        memory.visits += 1
        walk = self.last_walk
        transition: tuple[Any, ...] | None = None
        old_mem = self.world.maps.get(prev.map)
        if (walk is not None and walk[3] == self.tick - 1 and walk[0] == prev.map and old_mem is not None
                and (old_mem.width == 0 or (0 <= walk[1][0] < old_mem.width and 0 <= walk[1][1] < old_mem.height))):
            old_info = self.world.maps[prev.map]
            (px, py), direction = walk[1], walk[2]
            dx, dy = DELTAS[direction]
            nx, ny = px + dx, py + dy
            if not (0 <= nx < old_info.width and 0 <= ny < old_info.height) and direction in old_info.connections:
                self.world.record_connection(prev.map, direction, snap.map, (snap.x, snap.y), (px, py))
                transition = ("conn", prev.map, direction)
            else:
                cell = (nx, ny) if (nx, ny) in old_info.warps else (px, py)
                if cell in old_info.warps:
                    self.world.record_warp(prev.map, cell, snap.map, (snap.x, snap.y))
                    self.stats["warps"] += 1
                    transition = ("warp", prev.map, cell)
            if transition is not None:
                self.note_transition(transition, prev.map, snap.map)
        self.entry = self.world.entry_id(transition[0], prev.map, transition[2]) if transition is not None else None
        if transition is not None:
            # The door worked: pushes spent on it (a mat entered sideways needs one extra push each
            # visit) must not pile up over 100 visits into a bogus "cannot use" that tabus the only exit.
            self.push_tries.pop(transition, None)
            self.fail_count.pop(transition, None)
        self.visit_links = {}
        self.stats["maps"] = len(self.world.visited_maps)
        self.note_window_entry(snap.map)
        # Travel plan: a multi-map trip keeps its destination across intermediate maps (hysteresis),
        # otherwise every map re-decides from scratch and the agent oscillates on the border.
        locked = self.plan is not None and self.plan.get("locked", False)
        if self.target is not None and self.target.kind == "route" and self.target.key[1] != snap.map and not locked:
            if self.plan is None or self.plan["dest"] != self.target.key[1]:
                self.plan = {"dest": self.target.key[1], "since": self.tick}
        if self.plan is not None and (self.plan["dest"] == snap.map or self.tick - self.plan["since"] > PLAN_TICKS):
            self.plan = None
        self.update_detour(snap)
        why = self.goal
        self.came_from = (prev.map, self.tick)
        self.target = None
        self.settle_until = self.tick + 3
        self.ad.invalidate()
        name = self.ad.map_name(snap.map)
        if first:
            self.fresh = (snap.map, self.tick + FRESH_TICKS)
            self.gain("new_map", 1, snap, f"Nuevo mapa: {name}")
        else:
            self.log(f"Entra a {name} ({why[:60]})")

    def track_gate(self, prev: Snapshot, snap: Snapshot) -> None:
        """Guard detection: a dialog right after a walk step that hands the player back no further along."""
        if snap.mode == "battle" or snap.battle is not None:
            self.gates.cancel()
        elif snap.mode == "text" and prev.mode != "text":
            walk = self.last_walk
            if walk is not None and walk[0] == snap.map:
                talked = self.last_talk is not None and self.last_talk["tick"] >= walk[3]
                # A battle since that step explains the text box (the 'gained N EXP' lines after a wild
                # fight): it is not a guard turning the player back. This falsely locked Route 30's way home.
                talked = talked or self.last_battle_tick >= walk[3]
                self.gates.dialog_started(snap.map, walk[1], walk[2], self.tick, snap.badges, walk[3], talked,
                                          self.gate_exit(self.target, snap.map))
        elif snap.mode == "overworld" and not snap.joy_locked and self.gates.pending is not None:
            self.gates.dialog_ended(snap.map, (snap.x, snap.y), self.tick, self.ad.frame_count)
        pushed = self.gates.confirmed(self.ad.frame_count)
        if pushed is not None:
            self.gate_lock(pushed["exit"], pushed["badges"])

    @staticmethod
    def gate_exit(target: Target | None, key: MapKey) -> tuple[Any, ...] | None:
        """The exit a target heads for (what a guard can lock): a warp, a connection or the map frontier."""
        if target is None:
            return None
        if target.kind == "route" and target.via is not None:
            return tuple(target.via)
        if target.key[0] in ("warp", "conn"):
            return tuple(target.key)
        if target.kind == "coverage":
            return ("coverage", key)
        return None

    def crossed_before(self, exit_key: tuple[Any, ...]) -> bool:
        """The warp / connection was already used successfully: badges only ever open doors, so a text
        box on the way is a cutscene or an NPC, not a guard (Cherrygrove -> Route 30 was locked that way)."""
        if len(exit_key) < 3:
            return False
        memory = self.world.maps.get(exit_key[1])
        if memory is None:
            return False
        if exit_key[0] == "warp":
            return exit_key[2] in memory.warps_used
        if exit_key[0] == "conn":
            return exit_key[2] in memory.connections_used
        return False

    def gate_lock(self, exit_key: tuple[Any, ...], badges: int) -> None:
        if self.gates.is_locked(exit_key, badges) or self.crossed_before(exit_key):
            return
        if len(exit_key) > 1:
            self.hint_detour(exit_key[1])
        if not self.gates.strike(exit_key, badges):
            self.log(f"{self.ad.map_name(exit_key[1]) if len(exit_key) > 1 else '?'}: posible guardia en "
                     f"{exit_key[0]} (1 rechazo, se confirma al repetirse)")
            return
        if not self.gates.lock(exit_key, badges):
            return
        self.stats["gate_locks"] = self.stats.get("gate_locks", 0) + 1
        where = self.ad.map_name(exit_key[1]) if len(exit_key) > 1 else "?"
        self.log(f"{where}: un guardia nos devolvio con {badges} medallas; salida {exit_key[0]} "
                 f"{exit_key[2] if len(exit_key) > 2 else ''} bloqueada hasta la siguiente medalla")
        self.stuck_events.append({"kind": "gate", "frame": self.ad.frame_count, "exit": str(exit_key),
                                  "badges": badges})
        self.target = None

    def note_transition(self, transition: tuple[Any, ...], src: MapKey, dest: MapKey) -> None:
        """Map-level cycle detection: A->B->A->B... with no progress means both exits are a trap."""
        self.transitions.append((self.tick, transition, src, dest, self.progress_events))
        recent = list(self.transitions)[-PINGPONG_HOPS:]
        if len(recent) < PINGPONG_HOPS or recent[-1][0] - recent[0][0] > PINGPONG_TICKS:
            return
        # A<->B, or a hub with two spokes (A->B->A->C->A->B: Ruinas de Alfa's courtyard): all hops inside <= 3 maps.
        pair = {m for r in recent for m in (r[2], r[3])}
        if len(pair) > PINGPONG_MAPS or recent[0][4] != self.progress_events:
            return
        names = " <-> ".join(self.ad.map_name(k) for k in sorted(pair))
        self.stats["pingpong"] = self.stats.get("pingpong", 0) + 1
        self.log(f"Ciclo entre mapas detectado ({names}): salidas usadas a la lista tabu")
        for _, used, _, to, _ in recent:
            self.set_tabu(used, 4000)
            self.set_tabu(("route", to), 2500)
        self.transitions.clear()
        self.plan = None
        self.stuck_events.append({"kind": "pingpong", "frame": self.ad.frame_count, "maps": sorted(pair)})

    # ================================================================== dead-end clusters
    def known_transitions(self) -> int:
        return sum(len(m.warps_used) + len(m.connections_used) for m in self.world.maps.values())

    def note_window_entry(self, key: MapKey) -> None:
        """Count map entries since the last gain; a small set of maps that soaks up many of them is a dead end.

        A gain = story progress (event, new map, item, party, badge) or a transition used for the first time
        (a Mt. Moon ladder). Entries after that with nothing learned are the agent re-walking the same
        doors: Ruinas de Alfa's chambers (puzzle rooms) kept it for 400k frames, 389 entries into one hall."""
        mark = (self.strong_events, self.known_transitions())
        if mark != self.window_mark:
            self.window_mark = mark
            self.window_entries.clear()
        counts = self.window_entries
        counts[key] = counts.get(key, 0) + 1
        if sum(counts.values()) < DEAD_ENTRIES:
            return
        repeated = {k for k, c in counts.items() if c >= DEAD_MIN_VISITS}
        # Route 32 shows up in the window too (the way into the ruins) but it is open world with a frontier of its
        # own: only warp-linked interiors (no edge connections) can be a dead end.
        cluster = {k for k in repeated if not self.world.mem(k).connections}
        covered = sum(counts[k] for k in repeated)
        counts.clear()
        if 2 <= len(cluster) <= DEAD_MAX_MAPS and covered >= 0.8 * DEAD_ENTRIES:
            self.mark_dead(cluster, "entradas repetidas sin avance")

    def deep_enough(self, key: MapKey) -> bool:
        """The map has been walked far enough to judge it: a cave entered once or twice and left at the door
        (Slowpoke Well behind Azalea's Rocket) has shown us nothing yet."""
        memory = self.world.maps.get(key)
        if memory is None:
            return False
        return len(memory.visited) >= min(DEAD_MIN_CELLS, max(memory.walkable, 1))

    def mark_dead(self, maps: "set[MapKey] | frozenset[MapKey]", why: str) -> None:
        fresh = [k for k in maps if self.dead_maps.get(k) != self.cur_badges and self.deep_enough(k)]
        if not fresh:
            return
        for key in fresh:
            self.dead_maps[key] = self.cur_badges
        self.stats["dead_ends"] = self.stats.get("dead_ends", 0) + 1
        names = ", ".join(sorted(self.ad.map_name(k) for k in fresh))
        self.log(f"Region sin salida ({why}): {names}; su frontera deja de valer hasta la siguiente medalla")
        self.stuck_events.append({"kind": "dead_end", "frame": self.ad.frame_count, "maps": sorted(fresh)})
        self.plan = None
        self.target = None

    def dead_active(self, key: MapKey) -> bool:
        """The map's frontier (new doors, coverage) is worthless: it is part of a dead end for this badge count."""
        return self.dead_maps.get(key) == self.cur_badges and not self.dead_exempt(key)

    def dead_exempt(self, key: MapKey) -> bool:
        return (key == self.gym_goal or (self.return_mode is not None and key in self.return_mode["targets"])
                or (self.detour is not None and key == self.detour["dest"]))

    def refresh_dead(self, parents_of: dict[MapKey, list[MapKey]]) -> None:
        """``dead_now``: dead maps plus the never-entered maps whose every known parent is dead."""
        dead = {k for k, badges in self.dead_maps.items() if badges == self.cur_badges and not self.dead_exempt(k)}
        now = set(dead)
        if dead:
            for key, parents in parents_of.items():
                if key not in dead and self.world.mem(key).visits == 0 and all(p in dead for p in parents):
                    now.add(key)
        self.dead_now = now

    def on_heal(self, prev: Snapshot, snap: Snapshot) -> None:
        via = "other"
        spot = None
        if prev.able_count == 0 or self.flags.intersection({"blackout_pending"}):
            via = "blackout"
            self.flags.discard("blackout_pending")
        elif (self.last_talk is not None and self.tick - self.last_talk["tick"] < HEAL_TALK_TICKS
              and self.last_talk["map"] == snap.map):
            via = "talk"
            spot = dict(self.last_talk)
        self.stats["heals"] += 1
        self.firsts.setdefault("heal", self.ad.frame_count)
        lines = list(self.recent_lines)[-6:]
        self.kb.learn_heal(self.ad.key, self.ad.heal_signature(), lines, via)
        if spot is not None:
            key = (spot["map"], spot["cell"])
            if all((s["map"], s["cell"]) != key for s in self.heal_spots):
                self.heal_spots.append(spot)
                self.log(f"Lugar de curacion aprendido: {self.ad.map_name(spot['map'])} {spot['cell']}")
        self.flags.add("healed_once")
        self.gain("heal", 1, snap, f"Equipo curado ({via}) en {self.ad.map_name(snap.map)}")

    def check_milestones(self, snap: Snapshot) -> None:
        visited = set(self.world.visited_maps)
        for name in self.ad.milestones(snap, visited, self.flags):
            if name not in self.milestones:
                self.milestones[name] = {"frame": self.ad.frame_count, "tick": self.tick,
                                         "wall_s": round(time.time() - self.start_wall, 1),
                                         "maps_visited": len(visited), "battles": self.stats["battles"],
                                         "wins": self.stats["wins"], "losses": self.stats["losses"],
                                         "actions": self.stats["actions"], "stalls": self.stats["stalls"],
                                         "wasted": self.wasted_actions()}
                self.log(f"HITO: {name}")
                self.save_state_file(f"m_{name}")
                self.merge_kb()
                self.timeline.append({"milestone": name, **self.milestones[name]})

    # ================================================================== story-return pattern
    def start_return_mode(self, snap: Snapshot, items: list[int]) -> None:
        story_maps = sorted(((m.story, k) for k, m in self.world.maps.items() if m.story > 0 and k != snap.map),
                            reverse=True)
        if not story_maps:
            return
        self.return_mode = {"since": self.tick, "items": items, "map": snap.map,
                            "targets": [k for _, k in story_maps[:2]]}
        names = ", ".join(self.ad.map_name(k) for _, k in story_maps[:2])
        belief = self.return_belief()
        self.plan = {"dest": story_maps[0][1], "since": self.tick, "locked": True}
        self.log(f"Patron 'volver al lugar de la historia' activado ({names}; creencia {belief:.2f})")

    def finish_return_mode(self, success: bool, snap: Snapshot) -> None:
        if self.return_mode is None:
            return
        if self.plan is not None and self.plan.get("locked"):
            self.plan = None
        self.kb.observe_skill("story_return", success, phase=f"{self.ad.key}:{self.cur_badges}")
        stats = self.kb.skills["story_return"]
        self.log(f"Patron 'volver' {'confirmado' if success else 'fallido'} ({stats['success']}/{stats['tries']}, "
                 f"creencia {self.return_belief():.2f})")
        self.unresolved_quest = None if success else list(self.return_mode["items"])
        self.return_mode = None

    def return_boost(self, key: MapKey) -> float:
        if self.return_mode is None:
            return 1.0
        if self.tick - self.return_mode["since"] > 6000:
            self.finish_return_mode(False, self.prev) if self.prev is not None else None
            return 1.0
        if key not in self.return_mode["targets"]:
            return 1.0
        return 1.0 + 8.0 * self.return_belief()

    def return_belief(self) -> float:
        """Beta(1,1)-smoothed success rate of the 'go back where the story was' pattern.

        Optimistic on a cold start (0.5) so a first quest item is actually brought back. Evidence is
        windowed per game phase with capped failures and a floor once it has worked (see
        :meth:`KnowledgeBase.skill_belief`), so one long stuck stretch cannot disable it."""
        return self.kb.skill_belief("story_return")

    # ================================================================== text / menus / naming
    def text_tick(self, snap: Snapshot) -> None:
        self.goal = "Leer dialogo"
        if snap.screen.prompt or (not snap.screen.textbox and self.static_ticks > 3):
            self.ad.press("A", 3, 8)
        elif self.static_ticks > 15:
            self.ad.press("B", 3, 8)
            if self.static_ticks > 60:
                self.ad.press("A", 3, 8)
        else:
            self.ad.wait(6)

    def question_text(self) -> str:
        return " ".join(list(self.recent_lines)[-3:])

    def menu_tick(self, snap: Snapshot) -> None:
        menu = snap.screen.menu
        assert menu is not None
        if len(menu.options) == 2:
            self.answer_question(snap, menu)
            return
        if self.learn_ctx is not None and self.learn_ctx.get("stage") == "forget":
            self.forget_move(snap, menu)
            return
        # Unknown overworld menu (shop, PC, START...): leave it.
        self.goal = "Cerrar menu"
        self.stats["menu_exits"] += 1
        self.ad.press("B", 3, 10)

    def decide_question(self, question: str, snap: Snapshot) -> tuple[str, str]:
        text = fold(question)
        type_words = self.ad.type_words()
        if not snap.party:
            for word, type_name in type_words.items():
                if fold(word) in text:
                    preference = self.kb.skills.get("starter_preference", {}).get("order",
                                                                                 DEFAULT_STARTER_PREFERENCE)
                    rank = preference.index(type_name) if type_name in preference else len(preference)
                    if rank <= self.declined_starters:
                        return "yes", f"Elegir inicial tipo {type_name} (preferencia {preference})"
                    self.declined_starters += 1
                    return "no", f"Rechazar inicial tipo {type_name}; se prefiere {preference[0]}"
        move = self.ad.find_move_in_text(question)
        if move is not None and snap.party:
            if self.learn_ctx is not None and self.learn_ctx.get("move") == move.name \
                    and self.learn_ctx.get("stage") == "declined":
                self.learn_ctx = None
                return "yes", f"Confirmar no aprender {move.name}"
            mon = self.mon_named_in(question, snap) or snap.party[0]
            if len(mon.moves) >= 4:
                worst = min(range(len(mon.moves)), key=lambda i: self.move_value(mon.moves[i], mon))
                if self.move_value(move, mon) > self.move_value(mon.moves[worst], mon) * 1.1:
                    self.learn_ctx = {"move": move.name, "stage": "forget", "slot": worst, "mon": mon.name}
                    return "yes", f"Aprender {move.name} olvidando {mon.moves[worst].name}"
                self.learn_ctx = {"move": move.name, "stage": "declined"}
                return "no", f"No aprender {move.name} (peor que los actuales)"
        heal_words = self.kb.heal_words(2)
        if self.target is not None and self.target.kind == "heal":
            return "yes", "Curar equipo (objetivo de curacion)"
        if heal_words and sum(1 for w in words(question) if w in heal_words) >= 2:
            return "yes", "Pregunta con palabras de curacion (aprendido)"
        answer, strength = self.kb.answer(question)
        if strength >= 0.9:
            return answer, f"Respuesta aprendida ({answer}, evidencia {strength:.1f})"
        return "yes", "Por defecto: aceptar (avanza la historia)"

    def answer_question(self, snap: Snapshot, menu: MenuInfo) -> None:
        question = self.question_text()
        signature = fold(question)[-60:]
        self.stats["yesno"] += 1
        seen = self.questions_seen.get(signature)
        if seen is not None and self.tick - seen < 400 and self.question is None:
            self.stats["repeated_questions"] += 1
        self.questions_seen[signature] = self.tick
        answer, reason = self.decide_question(question, snap)
        self.goal = f"Responder '{answer}': {reason}"
        self.log(f"Pregunta: '{question[-70:]}' -> {answer} ({reason})")
        if answer == "yes":
            if menu.selected not in (0, -1):
                self.ad.press("up", 2, 6)
            self.ad.press("A", 3, 10)
        else:
            self.ad.press("B", 3, 10)
            talk = self.last_talk
            if talk is not None and talk.get("npc") is not None and self.tick - talk["tick"] < 200:
                # Declined an offer: the look-alike objects next to it (the other starter balls)
                # are the alternatives, talk to them again even without story progress.
                memory = self.world.mem(talk["map"])
                sprite = memory.npcs.get(talk["npc"], (0, 0, -1, False))[2]
                for index, data in memory.npcs.items():
                    if index != talk["npc"] and data[2] == sprite:
                        memory.talked.pop(index, None)
                        self.tabu.pop(("npc", talk["map"], index), None)
        for _ in range(12):  # wait until the menu is gone so one question gets one answer
            current = self.ad.screen().menu
            if current is None or current.options != menu.options:
                break
            self.ad.wait(4)
        self.question = {"text": question, "sig": signature, "answer": answer, "tick": self.tick,
                         "progress": False, "naming": False}

    def evaluate_question(self, snap: Snapshot) -> None:
        q = self.question
        if q is None:
            return
        age = self.tick - q["tick"]
        if snap.mode == "naming" and not q["naming"]:
            q["naming"] = True
            other = "no" if q["answer"] == "yes" else "yes"
            self.kb.learn_answer(q["text"], other, 2.0)
            self.stats["wrong_answers"] += 1
            self.log("La respuesta abrio un teclado de nombre: aprendido responder lo contrario")
        if age > 3 and snap.mode == "menu" and snap.screen.menu is not None and len(snap.screen.menu.options) == 2:
            if fold(self.question_text())[-60:] == q["sig"] and age < 300:
                other = "no" if q["answer"] == "yes" else "yes"
                if not q.get("repeat_learned"):
                    self.kb.learn_answer(q["text"], other, 1.0)
                    q["repeat_learned"] = True
                    self.stats["wrong_answers"] += 1
                    self.log("La misma pregunta se repite: aprendido responder lo contrario")
        if age > 120:
            if q["progress"] and not q["naming"]:
                self.kb.learn_answer(q["text"], q["answer"], 1.0)
            self.question = None

    def naming_tick(self, snap: Snapshot) -> None:
        self.goal = "Salir del teclado de nombre"
        if self.naming_tries == 0:
            self.stats["naming_screens"] += 1
        known = self.kb.skills.get("naming_exit", {}).get("keys")
        candidates: list[list[str]] = [["START"], ["START", "A"], ["B", "B", "B", "START", "A"], ["A"]]
        sequence = list(known) if known and self.naming_tries < 2 else candidates[self.naming_tries % len(candidates)]
        self.naming_seq = sequence
        for key in sequence:
            self.ad.press(key, 3, 12)
            self.stats["naming_presses"] += 1
        self.naming_tries += 1
        self.ad.wait(20)
        if not self.ad.screen().naming:
            entry = self.kb.skills.setdefault("naming_exit", {"keys": sequence, "n": 0})
            entry["keys"], entry["n"] = sequence, entry.get("n", 0) + 1
            self.log(f"Teclado de nombre cerrado con {sequence} tras {self.naming_tries} intentos")
            self.naming_tries = 0

    def forget_move(self, snap: Snapshot, menu: MenuInfo) -> None:
        assert self.learn_ctx is not None
        slot = int(self.learn_ctx.get("slot", 0))
        self.goal = f"Olvidar movimiento {slot} para aprender {self.learn_ctx.get('move')}"
        for _ in range(6):
            index = self.ad.menu_index()
            if index == slot:
                break
            self.ad.press("down" if index < slot else "up", 2, 6)
        self.ad.press("A", 3, 10)
        self.log(f"Aprende {self.learn_ctx.get('move')} (olvida ranura {slot})")
        self.learn_ctx = None

    def mon_named_in(self, text: str, snap: Snapshot) -> MonInfo | None:
        folded = fold(text)
        for mon in snap.party:
            if mon.name and fold(mon.name) in folded:
                return mon
        return None

    def move_value(self, move: MoveInfo, mon: MonInfo) -> float:
        if move.power <= 1:
            return 12.0
        stab = 1.5 if move.type in mon.types else 1.0
        return move.power * max(move.accuracy, 30) / 100.0 * stab

    # ================================================================== battle
    def on_battle_start(self, snap: Snapshot) -> None:
        assert snap.battle is not None
        self.last_battle_tick = self.tick
        self.stats["battles"] += 1
        enemy = snap.battle.enemy
        self.battle = {"kind": snap.battle.kind, "start_tick": self.tick, "start_frame": self.ad.frame_count,
                       "enemy_levels": {enemy.level} if enemy else set(), "turns": 0, "choice": None,
                       "reason": "", "enemy_fainted": False, "caught": False, "ran": False, "eff": None,
                       "enemies": [enemy.name] if enemy else [], "run_failed": 0, "run_fail_turn": 0}
        self.turn_choice = None
        self.pending_attack = None
        self.attack_ctx = None
        who = f"{enemy.name} nv{enemy.level}" if enemy else "?"
        self.log(f"Combate {'salvaje' if snap.battle.kind == 'wild' else 'contra entrenador'}: {who}")

    def on_battle_end(self, prev: Snapshot, snap: Snapshot) -> None:
        battle = self.battle
        self.battle = None
        self.last_battle_tick = self.tick
        if battle is None:
            return
        if self.pending_probe is not None and self.pending_probe.get("expected") in (None, "run"):
            self.resolve_probe("run")
        self.pending_probe = None
        self.finish_attack(prev)
        if snap.able_count == 0 or (prev.party and prev.able_count == 0):
            self.stats["losses"] += 1
            self.stats["blackouts"] += 1
            self.flags.add("blackout_pending")
            levels = battle["enemy_levels"] or {5}
            own = max((m.level for m in prev.party), default=1)
            want = max(levels) + (2 if battle["kind"] == "trainer" else 1)
            want = min(want, own + 3)  # misread/stale levels must not send it grinding forever
            if own >= max(levels) + 2:
                want = 0  # out-levelled the enemy: the team was simply not healed
            self.train_level = max(self.train_level, want)
            self.log(f"Derrota contra {battle['enemies']}: entrenar hasta nv{self.train_level}")
            if self.ad.is_gym(prev.map) and self.train_level > 0:
                self.gym_need[prev.map] = max(self.gym_need.get(prev.map, 0), self.train_level)
        elif battle.get("caught"):
            self.stats["caught"] += 1
            self.log("Pokemon capturado")
        elif battle.get("ran") and not battle.get("enemy_fainted"):
            self.stats["ran"] += 1
            self.log("Huida del combate")
        else:
            self.stats["wins"] += 1
            if "first_battle_won" not in self.flags:
                self.flags.add("first_battle_won")
            if battle["kind"] == "trainer":
                self.flags.add("trainer_won")
                self.flags.add(f"trainer_won@{snap.map[0]}.{snap.map[1]}")
            self.gain("win", 1, snap, f"Combate ganado ({battle['kind']}) contra {battle['enemies']}")
        self.turn_choice = None

    def battle_tick(self, snap: Snapshot) -> None:
        battle = snap.battle
        if self.battle is None and battle is not None:
            self.on_battle_start(snap)
        if battle is not None and battle.enemy is not None and self.battle is not None:
            enemy = battle.enemy
            if not self.battle["enemies"] or self.battle["enemies"][-1] != enemy.name:
                self.battle["enemies"].append(enemy.name)
            self.battle["enemy_levels"].add(enemy.level)
            if enemy.hp == 0:
                self.battle["enemy_fainted"] = True
        if battle is not None and battle.me is not None and self.battle is not None and battle.me.hp == 0:
            downed = self.battle.setdefault("own_fainted", set())
            if battle.me.species_id not in downed:
                downed.add(battle.me.species_id)
                self.stats["faints"] += 1
        screen = snap.screen
        menu = screen.menu
        self.scan_battle_text(snap)
        if menu is None:
            if self.pending_probe is not None:
                self.pending_probe["left"] = True
            self.goal = "Combate: texto"
            if screen.prompt:
                self.ad.press("A", 3, 8)
            elif self.static_ticks > 20:
                self.ad.press("B", 3, 8)
            else:
                self.ad.wait(4)
            return
        kind = self.classify_battle_menu(snap, menu)
        probe = self.pending_probe
        if probe is not None and menu.options == probe["options"]:
            if probe["left"] and kind == "main":
                # Text and back to the same menu: the option tried to flee ("can't escape").
                self.resolve_probe("run")
                if self.battle is not None and getattr(self.turn_choice, "kind", "") == "run":
                    self.battle["run_failed"] += 1
                    self.battle["run_fail_turn"] = self.battle["turns"]
                    self.log(f"No se pudo huir ({self.battle['run_failed']}): atrapado en el combate")
            elif self.tick - probe["tick"] < 30:
                self.ad.wait(4)  # the selection is still being processed
                return
            else:
                self.pending_probe = None
        if self.pending_probe is not None and kind in ("moves", "party", "other"):
            self.resolve_probe({"moves": "fight", "party": "pokemon", "other": "bag"}[kind])
        if kind == "yesno":
            self.battle_question(snap, menu)
        elif kind == "main":
            self.battle_main(snap, menu)
        elif kind == "moves":
            self.battle_moves(snap, menu)
        elif kind == "party":
            self.battle_party(snap, menu)
        elif kind == "submenu":
            self.goal = "Combate: confirmar cambio"
            for _ in range(4):
                if self.ad.screen().menu is None or (self.ad.screen().menu or menu).selected == 0:
                    break
                self.ad.press("up", 2, 6)
            self.ad.press("A", 3, 10)
        else:
            self.goal = "Combate: cerrar menu desconocido"
            self.ad.press("B", 3, 10)

    def resolve_probe(self, meaning: str) -> None:
        probe = self.pending_probe
        self.pending_probe = None
        if probe is None:
            return
        self.kb.learn_menu(probe["label"], meaning, self.ad.key)
        if probe.get("expected") != meaning:
            if probe.get("expected") is not None:
                self.stats["menu_relearned"] = self.stats.get("menu_relearned", 0) + 1
            self.log(f"Menu aprendido: '{probe['label']}' = {meaning}")

    def classify_battle_menu(self, snap: Snapshot, menu: MenuInfo) -> str:
        battle = snap.battle
        options = [fold(o) for o in menu.options]
        if battle is not None and battle.me is not None:
            move_names = {fold(m.name) for m in battle.me.moves}
            if options and sum(1 for o in options if o in move_names) >= max(1, min(2, len(move_names))):
                return "moves"
        party_names = [fold(m.name) for m in snap.party]
        rows = [fold(r) for r in snap.screen.rows]
        if party_names and menu.cursor_col <= 1:
            hits = sum(1 for name in party_names if any(name in row for row in rows[:12]))
            if hits >= min(2, len(party_names)):
                return "party"
        if len(menu.options) == 2:
            return "yesno"
        meanings = [self.kb.menu_meaning(o) for o in menu.options]
        if "fight" in meanings or (len(menu.options) == 4 and menu.cursor_row >= 12):
            return "main"
        if len(menu.options) == 3 and self.turn_choice is not None and getattr(self.turn_choice, "kind", "") == "switch":
            return "submenu"
        return "other"

    def battle_question(self, snap: Snapshot, menu: MenuInfo) -> None:
        question = self.question_text()
        move = self.ad.find_move_in_text(question)
        if move is not None:
            self.answer_question(snap, menu)
            return
        # "Use next POKeMON?" -> yes when someone can still fight; Gen 2 "switch?" prompts -> no.
        if snap.able_count > 0 and snap.battle is not None and snap.battle.me is not None and snap.battle.me.hp == 0:
            self.goal = "Combate: sacar otro Pokemon"
            self.ad.press("A", 3, 10)
        else:
            self.goal = "Combate: no cambiar"
            self.ad.press("B", 3, 10)

    def battle_view(self, snap: Snapshot) -> Any:
        from ares_u.brain.api import BattleView, MonView, MoveView, category_for

        generation = self.ad.generation

        def move_view(move: MoveInfo) -> Any:
            return MoveView(name=move.name, type=move.type, power=move.power, accuracy=move.accuracy, pp=move.pp,
                            category=category_for(move.type, move.power, generation), gen3_move_id=move.move_id,
                            max_pp=move.max_pp)

        def mon_view(mon: MonInfo, honest: bool) -> Any:
            # Own stats come from the battle struct, which already includes the stat stages (only accuracy and
            # evasion are not baked in); the foe's stats are estimated, so all of its stages are reported.
            stages = ({k: v for k, v in mon.stages.items() if k in ("acc", "eva")} if not honest else
                      dict(mon.stages)) if mon.stages else None
            return MonView(species=mon.name, national_dex=mon.national_dex, level=mon.level, hp=mon.hp,
                           max_hp=mon.max_hp, types=mon.types, status=mon.status,
                           moves=[] if honest else [move_view(m) for m in mon.moves],
                           stats=None if honest else dict(mon.stats), stages=stages)

        battle = snap.battle
        assert battle is not None and battle.me is not None and battle.enemy is not None
        party = [mon_view(m, False) for m in snap.party]
        active = battle.active_index if 0 <= battle.active_index < len(snap.party) else 0
        me = mon_view(battle.me, False)
        if active < len(party):
            party[active] = me
        return BattleView(game=self.ad.key, generation=generation, me=me, enemy=mon_view(battle.enemy, True),
                          party=party, active_index=active, is_wild=battle.kind == "wild",
                          can_switch=snap.able_count > 1, can_run=battle.kind == "wild" and not self.run_blocked(),
                          turn=self.battle["turns"]
                          if self.battle else 0)

    def load_brain(self) -> None:
        self.brain_loaded = True
        if not self.use_brain:
            return
        for module_name in ("ares_u.brain", "ares_u.brain.brain", "ares_u.brain.policy", "ares_u.brain.core"):
            try:
                module = importlib.import_module(module_name)
            except Exception:  # noqa: BLE001 - the brain is optional
                continue
            cls = getattr(module, "BattleBrain", None)
            if cls is not None:
                try:
                    self.brain = cls()
                    self.brain_name = f"ares_u.brain ({module_name}.BattleBrain)"
                    self.log(f"Cerebro de combate cargado: {module_name}")
                    return
                except Exception as exc:  # noqa: BLE001
                    self.log(f"Cerebro no disponible ({exc.__class__.__name__}); uso politica propia")
                    return

    def choose(self, snap: Snapshot) -> Any:
        from ares_u.brain.api import BrainChoice

        if not self.brain_loaded:
            self.load_brain()
        if self.brain is not None:
            try:
                choice = self.brain.choose(self.battle_view(snap))
                if choice.kind == "run" and self.run_blocked():
                    self.stats["run_blocked"] = self.stats.get("run_blocked", 0) + 1  # own policy: fight on
                elif choice.kind != "item" or self.can_use_items():
                    return choice
                else:
                    self.stats["brain_item_declined"] = self.stats.get("brain_item_declined", 0) + 1
            except Exception as exc:  # noqa: BLE001 - fall back to the own policy
                self.stats["brain_errors"] = self.stats.get("brain_errors", 0) + 1
                if self.stats["brain_errors"] <= 5:
                    self.log(f"Cerebro fallo ({exc.__class__.__name__}: {str(exc)[:60]}); politica propia")
        battle = snap.battle
        if battle is None or battle.me is None or battle.enemy is None:
            # Battle RAM not readable this frame (scripted tutorial battle, transition): first move.
            self.stats["battle_unreadable"] = self.stats.get("battle_unreadable", 0) + 1
            return BrainChoice(kind="move", index=0, reason="combate sin datos legibles: primer movimiento")
        me, enemy = battle.me, battle.enemy
        scores: dict[str, float] = {}
        best, best_value, best_eff = 0, -1.0, 1.0
        for index, move in enumerate(me.moves):
            if move.pp <= 0:
                continue
            eff, _ = self.kb.effectiveness(move.type, enemy.types, self.ad.generation, self.use_textbook)
            stab = 1.5 if move.type in me.types else 1.0
            if move.power > 1:
                value = move.power * max(move.accuracy, 30) / 100.0 * stab * eff
            else:
                value = 6.0 if (self.battle or {}).get("turns", 0) <= 1 and enemy.hp_fraction > 0.7 else 1.0
            scores[move.name] = round(value, 2)
            if value > best_value:
                best, best_value, best_eff = index, value, eff
        if best_value < 0:
            return BrainChoice(kind="move", index=0, reason="Sin PP: forcejeo", scores=scores)
        if (battle.kind == "wild" and me.hp_fraction < 0.2 and snap.able_count <= 1 and not self.run_blocked()
                and self.need_heal(snap)):
            return BrainChoice(kind="run", index=0, reason="Salvaje y PS muy bajos: huir para curar", scores=scores)
        move = me.moves[best]
        eff_word = {0.0: "sin efecto", 0.5: "poco eficaz", 0.25: "muy poco eficaz", 2.0: "super eficaz",
                    4.0: "x4"}.get(round(best_eff * 4) / 4, "neutro")
        return BrainChoice(kind="move", index=best, reason=f"{move.name} ({move.type}, poder {move.power}, "
                           f"{eff_word} contra {'/'.join(enemy.types)})", scores=scores)

    def can_use_items(self) -> bool:
        return False

    def run_blocked(self) -> bool:
        """Fleeing just failed repeatedly ("No puedes huir!": the foe traps us): fight on for a while instead of
        asking for 'run' every turn, which looped for 15M frames in one battle and never reached the healer."""
        battle = self.battle
        return (battle is not None and battle.get("run_failed", 0) >= RUN_FAIL_LIMIT
                and battle["turns"] - battle.get("run_fail_turn", 0) < RUN_COOLDOWN_TURNS)

    def battle_main(self, snap: Snapshot, menu: MenuInfo) -> None:
        if self.battle is not None:
            self.battle["turns"] += 1
        self.finish_attack(snap)
        choice = self.choose(snap)
        self.turn_choice = choice
        if self.battle is not None:
            self.battle["choice"] = f"{choice.kind}:{choice.index}"
            self.battle["reason"] = choice.reason
            self.battle["scores"] = dict(getattr(choice, "scores", {}) or {})
            if self.battle.get("kind") == "trainer" and snap.battle is not None and snap.battle.me and snap.battle.enemy:
                me, foe = snap.battle.me, snap.battle.enemy
                self.log(f"  turno {self.battle['turns']}: {me.name} nv{me.level} {me.hp_fraction:.0%} vs "
                         f"{foe.name} nv{foe.level} {foe.hp_fraction:.0%} -> {choice.kind}:{choice.index} ({choice.reason[:70]})")
        meaning = {"move": "fight", "switch": "pokemon", "run": "run", "item": "bag"}.get(choice.kind, "fight")
        labels = {self.kb.menu_meaning(o): i for i, o in enumerate(menu.options) if self.kb.menu_meaning(o)}
        if meaning == "run" and self.battle is not None:
            self.battle["ran"] = True
        if meaning in labels:
            index = labels[meaning]
        else:
            unknown = [i for i, o in enumerate(menu.options) if self.kb.menu_meaning(o) is None]
            if not unknown:
                index = 0
            else:
                # Probe: the first unknown option (the game usually puts FIGHT first).
                index = unknown[0]
                self.stats["menu_probes"] += 1
                self.log(f"Explorar opcion de menu desconocida '{menu.options[index]}'")
        self.goal = f"Combate: {choice.reason}"
        self.navigate_to(menu, index)
        self.pending_probe = {"label": menu.options[index], "tick": self.tick, "options": menu.options,
                              "left": False, "expected": self.kb.menu_meaning(menu.options[index])}
        self.ad.press("A", 3, 10)

    def navigate_to(self, menu: MenuInfo, index: int) -> None:
        """Move the cursor onto option ``index`` using the label positions on screen."""
        current = menu
        for _ in range(8):
            if current.selected == index or not current.positions:
                return
            row, col = current.positions[index]
            if current.cursor_row < row:
                self.ad.press("down", 2, 6)
            elif current.cursor_row > row:
                self.ad.press("up", 2, 6)
            elif current.cursor_col < col - 1:
                self.ad.press("right", 2, 6)
            else:
                self.ad.press("left", 2, 6)
            refreshed = self.ad.screen().menu
            if refreshed is None or len(refreshed.options) != len(menu.options):
                return
            current = refreshed

    def battle_moves(self, snap: Snapshot, menu: MenuInfo) -> None:
        battle = snap.battle
        assert battle is not None and battle.me is not None
        choice = self.turn_choice
        if choice is None or choice.kind != "move":
            choice = self.choose(snap)
            self.turn_choice = choice
        index = choice.index if 0 <= choice.index < len(battle.me.moves) else 0
        move = battle.me.moves[index]
        options = [fold(o) for o in menu.options]
        target = options.index(fold(move.name)) if fold(move.name) in options else index
        for _ in range(6):
            current = self.ad.screen().menu
            if current is None or current.selected == target:
                break
            self.ad.press("down" if current.selected < target else "up", 2, 6)
        self.goal = f"Combate: usar {move.name}"
        self.ad.press("A", 3, 10)
        enemy = battle.enemy
        self.count_attack_quality(battle.me.moves, move, enemy)
        self.pending_attack = {"move": move.name, "type": move.type, "power": move.power,
                               "enemy_types": enemy.types if enemy else (), "enemy_hp": enemy.hp if enemy else 0,
                               "enemy_species": enemy.species_id if enemy else -1, "effect": None,
                               "tick": self.tick}
        self.attack_ctx = None
        self.turn_choice = None

    def count_attack_quality(self, moves: "tuple[MoveInfo, ...] | list[MoveInfo]", chosen: MoveInfo,
                             enemy: MonInfo | None) -> None:
        """Generic evaluation counters: was a super-effective move available, was it chosen, was a bad one chosen.

        Effectiveness is judged with the generation's textbook chart (ground truth of the game) and is never fed
        back into any decision."""
        if enemy is None or not enemy.types or chosen.power <= 1:
            return
        generation = self.ad.generation

        def truth(move: MoveInfo) -> float:
            return textbook_multi(move.type, enemy.types, generation)

        self.stats["attack_turns"] += 1
        if any(m.power > 1 and m.pp > 0 and truth(m) > 1.0 for m in moves):
            self.stats["se_available"] += 1
            if truth(chosen) > 1.0:
                self.stats["se_chosen"] += 1
        multiplier = truth(chosen)
        if multiplier == 0.0:
            self.stats["immune_chosen"] += 1
        elif multiplier < 1.0:
            self.stats["nve_chosen"] += 1

    def battle_party(self, snap: Snapshot, menu: MenuInfo) -> None:
        battle = snap.battle
        choice = self.turn_choice
        forced = battle is None or battle.me is None or battle.me.hp == 0
        if choice is not None and choice.kind == "switch" and 0 <= choice.index < len(snap.party) and not forced:
            target = choice.index
        else:
            if not forced and choice is not None and choice.kind != "switch":
                # Came here by a probe: go back to the main menu.
                self.ad.press("B", 3, 10)
                return
            able = [i for i, m in enumerate(snap.party) if m.hp > 0]
            if not able:
                self.ad.press("B", 3, 10)
                return
            enemy = battle.enemy if battle is not None else None

            def score(i: int) -> float:
                mon = snap.party[i]
                best = 1.0
                if enemy is not None:
                    for move in mon.moves:
                        if move.power > 1 and move.pp > 0:
                            eff, _ = self.kb.effectiveness(move.type, enemy.types, self.ad.generation, self.use_textbook)
                            best = max(best, move.power * eff * (1.5 if move.type in mon.types else 1.0))
                return best * (0.3 + mon.hp_fraction) * mon.level

            target = max(able, key=score)
        self.goal = f"Combate: elegir {snap.party[target].name}"
        for _ in range(8):
            index = self.ad.menu_index()
            if index == target:
                break
            self.ad.press("down" if index < target else "up", 2, 6)
        self.ad.press("A", 3, 12)
        self.turn_choice = type("Switch", (), {"kind": "switch", "index": target})()

    def finish_attack(self, snap: Snapshot) -> None:
        attack = self.pending_attack
        if attack is None:
            return
        self.pending_attack = None
        if attack["effect"] is not None or attack["power"] <= 1:
            return
        battle = snap.battle
        enemy = battle.enemy if battle is not None else None
        damaged = enemy is not None and enemy.species_id == attack["enemy_species"] and enemy.hp < attack["enemy_hp"]
        fainted = enemy is None or enemy.hp == 0
        if damaged or (fainted and attack["enemy_hp"] > 0):
            self.kb.observe_effectiveness(attack["type"], tuple(attack["enemy_types"]), 1.0, self.ad.generation, 0.5)
            self.stats["type_obs"] += 1

    def scan_battle_text(self, snap: Snapshot) -> None:
        for line in snap.screen.lines:
            if line in self.seen_battle_lines:
                continue
            self.seen_battle_lines.append(line)
            text = fold(line)
            attack = self.pending_attack
            if attack is not None and fold(attack["move"]) in text:
                self.attack_ctx = {"who": "me", "type": attack["type"], "defenders": tuple(attack["enemy_types"])}
                continue
            move = self.ad.find_move_in_text(line)
            if move is not None and snap.battle is not None and snap.battle.me is not None:
                self.attack_ctx = {"who": "enemy", "type": move.type, "defenders": snap.battle.me.types}
                continue
            for phrase, multiplier in self.ad.effectiveness_phrases():
                if phrase in text and self.attack_ctx is not None:
                    ctx = self.attack_ctx
                    self.kb.observe_effectiveness(ctx["type"], tuple(ctx["defenders"]), multiplier,
                                                  self.ad.generation)
                    self.stats["type_obs"] += 1
                    if ctx["who"] == "me" and attack is not None:
                        attack["effect"] = multiplier
                    if self.battle is not None:
                        self.battle["eff"] = f"{ctx['type']}>{'/'.join(ctx['defenders'])} x{multiplier}"
                    self.log(f"Eficacia observada: {ctx['type']} contra {'/'.join(ctx['defenders'])} = x{multiplier}")
                    self.attack_ctx = None
                    break

    # ================================================================== overworld
    def need_heal(self, snap: Snapshot, urgent_only: bool = False) -> bool:
        if not snap.party:
            return False
        lead = snap.party[0]
        if snap.party_hp_fraction < 0.4 or snap.able_count == 0 or (lead.hp_fraction < 0.25 and snap.able_count <= 1):
            return True
        if urgent_only:
            return False
        if attack_pp_fraction(snap.party) < LOW_PP_FRACTION:
            return True  # nothing left to attack with: the Pokemon Center also restores PP
        # Before a gym: arrive healed (only when close, otherwise every scratch would send it back).
        # ...and only with a healer close by (a far one means walking back across the region).
        return (self.gym_goal is not None and self.gym_cost is not None and self.gym_cost <= GYM_NEAR_COST
                and snap.party_hp_fraction < GYM_HEAL_FRACTION and self.heal_cost is not None
                and self.heal_cost <= GYM_NEAR_COST)

    def heal_wanted(self, snap: Snapshot) -> bool:
        """Heal modes ('curar', 'buscar quien cure') for the route/target scoring.

        During a story detour only a really hurt team (not low PP, not 'arrive healed to a gym') outranks it."""
        return self.need_heal(snap, urgent_only=self.detour_active())

    def wasted_actions(self) -> int:
        """Actions that changed nothing: refused walks, random steps, wrong answers, reloads."""
        st = self.stats
        return int(st.get("walk_blocked", 0) + st.get("random_steps", 0) + st.get("wrong_answers", 0)
                   + st.get("repeated_questions", 0) + 50 * st.get("reloads", 0))

    # ------------------------------------------------------------------ gym director
    def gym_candidates(self) -> list[MapKey]:
        """Known gyms (visited or seen as a warp destination) without their badge, newest first."""
        order = {k: i for i, k in enumerate(self.world.visited_maps)}
        rank: dict[MapKey, int] = {}
        for key, memory in self.world.maps.items():
            dests = [d for d in memory.warps.values() if d is not None] + list(memory.connections.values())
            for dest in [key, *dests]:
                if not self.ad.is_gym(dest):
                    continue  # ranked by its newest town: a door seen long ago is an old gym
                rank[dest] = max(rank.get(dest, -1), order.get(dest, -1) if dest == key else order.get(key, -1))
        # A gym whose town came before the last badge was passed by for a reason (closed, later in
        # the story): only gyms found after the newest cleared one are candidates.
        floor = max((rank[k] for k in self.gyms_cleared if k in rank), default=-1)
        return [k for k in sorted(rank, key=lambda k: -rank[k]) if k not in self.gyms_cleared and rank[k] > floor]

    def update_gym_goal(self, snap: Snapshot) -> None:
        """Pick the newest open gym; it becomes a strong goal once the team is ready to challenge it."""
        self.gym_goal = None
        if not snap.party:
            return
        best = max(m.level for m in snap.party)
        for key in self.gym_candidates():
            if self.gym_locked.get(key) == snap.badges:
                continue  # its door did not open with this many badges: come back after the next one
            if best < self.gym_need.get(key, 0) or self.train_level > 0:
                return  # newest gym not ready: train first (older gyms are already beaten or locked)
            self.gym_goal = key
            return

    def gym_lock(self, key: MapKey, badges: int) -> None:
        if self.ad.is_gym(key) and self.gym_locked.get(key) != badges:
            self.gym_locked[key] = badges
            self.log(f"{self.ad.map_name(key)} cerrado con {badges} medallas: se intentara tras la siguiente")

    def training(self, snap: Snapshot) -> bool:
        if not snap.party or self.train_level <= 0:
            return False
        best = max(m.level for m in snap.party)
        if best >= self.train_level:
            self.log(f"Entrenamiento completado (nv{best} >= {self.train_level})")
            self.train_level = 0
            return False
        return True

    def overworld_tick(self, snap: Snapshot) -> None:
        if self.save_pending and snap.mode == "overworld" and snap.battle is None:
            self.lastgood = self.ad.save_state()
            self.lastgood_tick = self.tick
            self.save_pending = False
        if self.tick < self.settle_until:
            self.ad.invalidate()
            self.ad.wait(8)  # the new map's header/warps are still being loaded
            return
        info = self.ad.map_info()
        npcs = self.ad.npcs()
        self.update_gym_goal(snap)
        if self.gym_goal == info.key:
            self.gym_cost = 0
        memory = self.world.mem(info.key)
        cell = (snap.x, snap.y)
        if cell not in memory.visited:
            self.weak_tick = self.tick
        memory = self.world.observe(info, npcs, snap.x, snap.y)
        if self.anti_stuck(snap, info):
            return
        walkers = self.world.wanderers(info.key)
        npc_cells = {(n.x, n.y) for n in npcs if n.index not in walkers} | self.world.fogged_npc_cells(info.key, npcs)
        blocked = (self.world.blocked_cells(info.key) | npc_cells) - {cell}
        targets = self.local_targets(snap, info, npcs)
        goals: set[Cell] = set()
        for target in targets:
            goals.update(target.goals)
        # Every warp may be the first hop of a remote route, including the ones already used: a path
        # must be allowed to end on them (BFS never crosses warp cells otherwise).
        goals.update((w.x, w.y) for w in info.warps if info.inside(w.x, w.y))
        dist, parent = bfs(info, cell, blocked, goals)
        best: Target | None = None
        best_goal: Cell | None = None
        best_score = 0.0
        for target in targets:
            if self.is_tabu(target.key):
                continue
            reach = [(dist[c], c) for c in target.goals if c in dist and self.bad_goals.get((target.key, c), 0) < 2]
            if not reach:
                continue
            d, goal = min(reach)
            score = target.value / (1.0 + d / 30.0)
            if self.target is not None and target.key == self.target.key:
                score *= 1.4
            if score > best_score:
                best, best_goal, best_score = target, goal, score
        remote = self.remote_target(snap, info, dist)
        if remote is not None and remote[0] > best_score:
            best_score, best, best_goal = remote
        blocker = self.blocker_target(info, npcs, cell, targets, dist)
        if blocker is not None:
            reach = [(dist[c], c) for c in blocker.goals if c in dist]
            if reach:
                d, goal = min(reach)
                score = blocker.value / (1.0 + d / 30.0)
                if self.target is not None and blocker.key == self.target.key:
                    score *= 1.4
                if score > best_score:
                    best_score, best, best_goal = score, blocker, goal
        if best is None or best_goal is None:
            if self.dead_now:
                self.log("Sin objetivos fuera de las regiones sin salida: se reabren")
                self.dead_maps.clear()
                self.dead_now = set()
                self.window_entries.clear()
                return
            keep = {tuple(k) for record in self.blockers.values() for k in record["closed"]}
            soft = [k for k in self.gates.locked if tuple(k) not in keep]
            if soft and self.tick - self.release_tick > RELEASE_COOLDOWN:
                # Every road is shut by a guard verdict: a verdict can be a cutscene (Route 32), try them again.
                self.release_tick = self.tick
                for key in soft:
                    del self.gates.locked[key]
                self.gates.strikes.clear()
                self.log(f"Sin objetivos alcanzables: se reintentan {len(soft)} salidas cerradas por guardias")
                return
        if best is None or best_goal is None:
            self.goal = "Explorar al azar (sin objetivos alcanzables)"
            self.random_step(snap, info)
            return
        if self.target is None or self.target.key != best.key:
            self.target = best
            self.target_since = self.tick
            self.target_ticks = 0
            self.target_dist0 = dist.get(best_goal, 0)
        self.target_ticks += 1
        self.goal = self.describe_goal(best, info)
        if self.target_ticks > 3 * self.target_dist0 + 40:
            self.log(f"Objetivo abandonado por tiempo: {best.describe()}")
            door = best.via if best.key[0] == "route" else best.key
            if door is not None and door[0] == "warp" and door[1] == info.key:
                dest = memory.warps.get(door[2])  # the gym's own door would not let us in
                if dest is not None and dest == self.gym_goal:
                    self.gym_lock(dest, snap.badges)
            self.set_tabu(best.key, 1500)
            self.target = None
            return
        if cell == best_goal:
            self.execute(best, best_goal, snap, info)
            return
        direction = first_step(parent, cell, best_goal)
        if direction is None:
            self.execute(best, best_goal, snap, info)
            return
        self.do_walk(direction, snap, info, best)

    def blocker_target(self, info: MapInfo, npcs: list[Npc], cell: Cell, targets: list[Target],
                       dist: dict[Cell, int]) -> Target | None:
        """A standing NPC that is the only thing between the player and a wanted, unreached exit.

        Talking to it once ('talked') is not the end: a column of trainers in a one-wide corridor
        (Route 30) lets you pass only after their dialogs / battles, so it becomes a target again."""
        wanted: dict[tuple[Any, ...], dict[Cell, Direction | None]] = {}
        for target in targets:
            if (target.kind == "new_map" and target.key[0] in ("warp", "conn") and not self.is_tabu(target.key)
                    and not any(c in dist for c in target.goals)):
                wanted[target.key] = dict(target.goals)
        for exit_key, exit_goals in self.unreached_keys.items():
            if not any(c in dist for c in exit_goals):
                wanted.setdefault(exit_key, dict(exit_goals))
        goals: set[Cell] = set()
        for goal_map in wanted.values():
            goals.update(goal_map)
        for exit_goals in self.unreached_exits:
            if not any(c in dist for c in exit_goals):
                goals.update(exit_goals)
        if not goals:
            return None
        walkers = self.world.wanderers(info.key)
        npc_cells: dict[Cell, int] = {c: -1 for c in self.world.fogged_npc_cells(info.key, npcs)}
        npc_cells.update({(n.x, n.y): n.index for n in npcs if n.index not in walkers})
        walls = self.world.blocked_cells(info.key)
        index = blocking_npc(info, cell, walls, npc_cells, goals)
        if index is None or self.is_tabu(("unblock", info.key, index)):
            return None
        npc = next((n for n in npcs if n.index == index), None)
        if npc is None:
            return None
        state = self.unblock.setdefault((info.key, index), {"tries": 0, "waited": False, "pos": (npc.x, npc.y),
                                                            "sig": None, "total": 0})
        # the exits this very NPC keeps shut: what a give-up closes for the current badge count
        state["exits"] = [k for k, g in wanted.items() if blocking_npc(info, cell, walls, npc_cells, set(g)) == index]
        crowd = tuple(sorted((n.index, n.x, n.y) for n in npcs if n.index not in walkers and n.index != index))
        scene = state.get("sig") not in (None, crowd) and state.get("total", 0) < 3 * UNBLOCK_RETALKS
        if state["pos"] != (npc.x, npc.y) or scene:
            # It stepped aside, or the rest of a scripted column moved: the way may be opening up.
            state.update(tries=0, waited=False, pos=(npc.x, npc.y))
        state["sig"] = crowd
        stands = interaction_cells(info, npc.x, npc.y, counters=False)
        if not stands:
            return None
        return Target(key=("unblock", info.key, index), kind="unblock", value=self.kb.target_value("new_map"),
                      goals=dict(stands), interact=True, npc=index,
                      label=f"Despejar el paso: hablar con el NPC {index} que bloquea la salida")

    def note_unblock(self, info: MapInfo, target: Target) -> bool:
        """Before talking to a blocker; False = a wait for scripted movement was spent instead."""
        assert target.npc is not None
        state = self.unblock.setdefault((info.key, target.npc), {"tries": 0, "waited": False, "pos": None})
        if state["tries"] >= UNBLOCK_RETALKS and not state["waited"]:
            state["waited"] = True
            self.log(f"NPC {target.npc} sigue bloqueando la salida tras {state['tries']} charlas: esperando "
                     f"{UNBLOCK_WAIT_FRAMES} frames por si se mueve")
            for _ in range(UNBLOCK_WAIT_FRAMES // 60):
                self.ad.wait(60)
                if self.ad.dialog_open() or self.ad.in_battle():
                    break
            return False
        return True

    def after_unblock_talk(self, info: MapInfo, target: Target) -> None:
        assert target.npc is not None
        state = self.unblock.setdefault((info.key, target.npc), {"tries": 0, "waited": False, "pos": None})
        state["tries"] += 1
        state["total"] = state.get("total", 0) + 1
        if state["waited"] and state["tries"] > UNBLOCK_RETALKS:
            self.log(f"NPC {target.npc} no se aparta: se deja en paz {UNBLOCK_TABU} ticks")
            self.set_tabu(target.key, UNBLOCK_TABU)
            self.unblock.pop((info.key, target.npc), None)
            if self.note_giveup(info, target.npc, state):
                return  # persistent blocker: its exits are closed, no point in another story detour
            self.story_detour(info)

    def note_giveup(self, info: MapInfo, npc: int, state: dict[str, Any]) -> bool:
        """Count a give-up on a blocker; on the ``BLOCKER_GIVEUPS``-th (separate visits, NPC never moved, same
        badge count) close the exits it keeps shut until the next badge.

        The closure lives in :attr:`gates` (not in tabus), so neither amnesty nor a savestate reload
        reopens it and :meth:`World.route` does not plan through it. Route 36's Sudowoodo is the case:
        the way on is south (Route 32 -> Union Cave -> Azalea), not through the tree."""
        badges = self.cur_badges
        pos = state.get("pos")
        record = self.blockers.get((info.key, npc))
        if record is None or record["badges"] != badges or record["pos"] != pos:
            record = self.blockers[(info.key, npc)] = {"badges": badges, "pos": pos, "giveups": 0, "closed": []}
        record["giveups"] += 1
        if record["giveups"] < BLOCKER_GIVEUPS:
            return False
        closed = [k for k in state.get("exits", []) if self.gates.lock(k, badges)]
        record["closed"] = sorted({tuple(k) for k in record["closed"]} | {tuple(k) for k in closed}, key=str)
        for exit_key in closed:
            self.log(f"{self.ad.map_name(info.key)}: el NPC {npc} no se mueve tras {record['giveups']} visitas; "
                     f"salida {exit_key[0]} {exit_key[2]} cerrada hasta la siguiente medalla")
        self.stats["blocker_closures"] = self.stats.get("blocker_closures", 0) + len(closed)
        self.target = None
        return True

    def closed_blocker(self, key: MapKey, npc: int) -> bool:
        """A persistent blocker whose exits are closed for the current badge count: nothing to gain talking to it."""
        record = self.blockers.get((key, npc))
        return (record is not None and record["giveups"] >= BLOCKER_GIVEUPS and record["badges"] == self.cur_badges
                and bool(record["closed"]))

    def shut_exits(self, badges: int) -> set[tuple[Any, ...]]:
        """Exits of ANY map no route may cross now: guard locks / persistent blockers for this badge count, and the
        ones a standing NPC walled off a moment ago (Azalea's gym door behind its keeper: without this every house
        door offered a 'fresh entry' to try the same door again, a loop of 'Viajar a Mapa 8.5')."""
        for key in [k for k, t in self.npc_shut.items() if self.tick - t > NPC_SHUT_TICKS]:
            del self.npc_shut[key]
        shut = {k for k in self.gates.locked if k[0] in ("warp", "conn") and self.gates.is_locked(k, badges)}
        return shut | set(self.npc_shut)

    def map_work(self, key: MapKey) -> float:
        """Story work a map still holds: NPCs never talked to, doors never tried; a known map never entered is
        one piece of work in itself (the houses of a town)."""
        memory = self.world.maps.get(key)
        if memory is None:
            return 0.0
        if memory.visits == 0:
            return 1.0
        work = 0.0
        for index in memory.npcs:
            if (index in memory.talked or self.closed_blocker(key, index)
                    or self.is_tabu(("npc", key, index)) or self.is_tabu(("item", key, index))):
                continue
            work += 1.0
        for cell, dest in memory.warps.items():
            if (cell in memory.warps_used or self.gates.is_locked(("warp", key, cell), self.cur_badges)
                    or self.is_tabu(("warp", key, cell))):
                continue
            if dest is None or self.world.mem(dest).visits == 0:
                work += 1.0
        return work

    def nearest_story_work(self, origin: MapKey, exclude: "set[MapKey] | frozenset[MapKey]" = frozenset(),
                           radius: float | None = None) -> MapKey | None:
        """The map (not ``origin``) with story work left that is closest by route cost, most work first.

        Exits of ``origin`` that no path reaches (the Rocket in front of the well) or that are tabu / locked are
        not used to get there, and ``radius`` bounds the route cost."""
        shut = self.shut_exits(self.cur_badges)
        skip = {(k[0], k[2]) for k in self.unreached_keys if k[1] == origin}
        closed = {via for _, via in self.world.edges(origin)
                  if self.is_tabu((via[0], origin, via[1]))}
        routes = self.world.route(origin, entry=getattr(self, "entry", None), skip=skip, closed=closed, shut=shut)
        # A map behind a door we cannot use is not 'near' just because a house offers another way back into town.
        behind = {dest for dest, via in self.world.edges(origin) if via in skip or via in closed}
        best: tuple[float, float, MapKey] | None = None
        for key, (cost, via) in routes.items():
            if key == origin or via is None or key in exclude or key in behind or self.is_tabu(("route", key)) or key in self.dead_now:
                continue
            if radius is not None and cost > radius:
                continue
            work = self.map_work(key)
            if work <= 0:
                continue
            if best is None or (cost, -work) < (best[0], best[1]):
                best = (cost, -work, key)
        return best[2] if best is not None else None

    def story_detour(self, info: MapInfo) -> None:
        """A scripted blocker that never moves is a story gate: look for the scene that moves it.

        First the NEAREST maps (by route cost) with story work left: NPCs never talked to, doors never tried
        (Azalea: Kurt's house and the other houses). Only when the surroundings hold nothing does it go where
        the story last advanced (Route 30's column of kids only leaves once Elm's lab has been visited
        again). It sets its own boost (:meth:`detour_boost`), so it does not depend on the story_return
        belief, and heal modes only interrupt it when the team is really hurt. A story gain on the way
        reopens the exits this map's blockers had shut (:meth:`unlock_scene`)."""
        near = self.nearest_story_work(info.key, radius=SWEEP_RADIUS)
        if near is not None:
            self.start_detour(near, "Salida bloqueada por una escena: trabajo pendiente cercano",
                              gate_map=info.key, sweep=True)
            return
        best: tuple[float, MapKey] | None = None
        for key, memory in self.world.maps.items():
            if key == info.key or memory.visits == 0 or memory.story <= 0 or self.is_tabu(("route", key)):
                continue
            if best is None or memory.story > best[0]:
                best = (memory.story, key)
        if best is not None:
            self.start_detour(best[1], "Salida bloqueada por una escena", gate_map=info.key)

    def start_detour(self, dest: MapKey, why: str, gate_map: MapKey | None = None, sweep: bool = False,
                     swept: "list[MapKey] | None" = None) -> None:
        self.detour = {"dest": dest, "since": self.tick, "arrived": False, "gate_map": gate_map,
                       "sweep": sweep, "swept": list(swept or [])}
        self.plan = {"dest": dest, "since": self.tick, "locked": True}
        self.log(f"{why}: se vuelve a {self.ad.map_name(dest)} (historia)")

    def continue_sweep(self, detour: dict[str, Any], here: MapKey) -> None:
        """The sweep's map is done and no story gain reopened the gate: the next nearest map with work."""
        swept = [*detour.get("swept", []), detour["dest"]]
        if len(swept) >= DETOUR_SWEEP_MAX or detour.get("gate_map") is None:
            return
        nxt = self.nearest_story_work(detour["gate_map"], exclude=set(swept), radius=SWEEP_RADIUS)
        if nxt is not None:
            self.start_detour(nxt, "Barrido de historia", gate_map=detour["gate_map"], sweep=True, swept=swept)

    def hinted_map(self, here: MapKey) -> MapKey | None:
        """A visited map the last dialog sent us to ('...te espera en el CENTRO POKEMON'), nearest first.

        A scripted NPC that pushes the player back (Route 32's 'Espera! Por que corres?') names the place where
        the story goes on. Matched on the map's name: its leading words (at least two, 'centro pokemon') must
        appear in the text."""
        text = " " + " ".join(skeleton(line) for line in list(self.recent_lines)[-8:]) + " "
        if len(text) < 8:
            return None
        routes = self.world.route(here)
        best: tuple[float, MapKey] | None = None
        for key, memory in self.world.maps.items():
            if key == here or memory.visits == 0 or key not in routes:
                continue
            words = [w for w in fold(self.ad.map_name(key)).split() if w not in NAME_STOPWORDS]
            if not words or words[0] in ("mapa", "casa"):
                continue
            tokens = [t for t in (skeleton(w) for w in words) if t]
            hit = len(tokens) >= 2 and any(" " + " ".join(tokens[:n]) + " " in text for n in range(len(tokens), 1, -1))
            if hit and (best is None or routes[key][0] < best[0]):
                best = (float(routes[key][0]), key)
        return best[1] if best is not None else None

    def hint_detour(self, here: MapKey) -> None:
        if self.detour_active() or self.tick - self.hint_tick < HINT_COOLDOWN:
            return
        dest = self.hinted_map(here)
        if dest is None:
            return
        self.hint_tick = self.tick
        self.start_detour(dest, f"El dialogo que nos devolvio nombra un lugar", gate_map=here)

    def unlock_scene(self, gate_map: MapKey) -> None:
        """Story progress after a detour started by a push-back or a blocker: the exits of that map were not badge
        guards. Blocker closures reopen too (at most ``BLOCKER_REOPENS`` times per blocker): the Rocket at
        Azalea's well only steps aside once Kurt's scene has played."""
        keep: set[tuple[Any, ...]] = set()
        reopened = 0
        for (blocker_map, npc), record in self.blockers.items():
            if blocker_map == gate_map and record["closed"] and record.get("reopened", 0) < BLOCKER_REOPENS:
                record["reopened"] = record.get("reopened", 0) + 1
                for exit_key in record["closed"]:
                    self.gates.locked.pop(tuple(exit_key), None)
                reopened += len(record["closed"])
                record.update(giveups=0, closed=[])
                self.tabu.pop(("unblock", blocker_map, npc), None)
                self.unblock.pop((blocker_map, npc), None)
            else:
                keep.update(tuple(k) for k in record["closed"])
        gone = [k for k in self.gates.locked if len(k) > 1 and k[1] == gate_map and tuple(k) not in keep]
        for key in gone:
            del self.gates.locked[key]
        for key in [k for k in self.gates.strikes if len(k) > 1 and k[1] == gate_map]:
            del self.gates.strikes[key]
        if gone or reopened:
            self.log(f"Avance de historia tras el desvio: se reabren {len(gone) + reopened} salidas de "
                     f"{self.ad.map_name(gate_map)}")

    def detour_active(self) -> bool:
        if self.detour is not None and self.tick - self.detour["since"] > DETOUR_TICKS:
            self.log("Desvio de historia abandonado (tiempo)")
            self.detour = None
        return self.detour is not None

    def detour_boost(self, key: MapKey) -> float:
        if not self.detour_active() or self.detour is None or key != self.detour["dest"]:
            return 1.0
        return DETOUR_BOOST

    def update_detour(self, snap: Snapshot) -> None:
        """On arriving at the detour map its NPCs become talkable again; leaving it afterwards ends the detour."""
        if not self.detour_active() or self.detour is None:
            return
        if snap.map == self.detour["dest"] and not self.detour["arrived"]:
            self.detour["arrived"] = True
            memory = self.world.mem(snap.map)
            memory.talked.clear()
            for key in [k for k in self.tabu if len(k) == 3 and k[0] in ("npc", "retalk", "item") and k[1] == snap.map]:
                del self.tabu[key]
            self.log(f"Desvio de historia: llegado a {self.ad.map_name(snap.map)}, se vuelve a hablar con todos")
        elif self.detour["arrived"] and snap.map != self.detour["dest"]:
            done, self.detour = self.detour, None
            if done.get("sweep"):
                self.continue_sweep(done, snap.map)

    def describe_goal(self, target: Target, info: MapInfo) -> str:
        kind = target.kind
        if kind == "heal":
            return f"Curar al equipo en {info.name}"
        if kind == "heal_probe":
            return f"Pedir curacion al personaje del mostrador ({info.name})"
        if kind == "route":
            return target.label
        if kind == "new_map":
            return f"Explorar: salida nueva en {info.name}"
        if kind == "npc":
            return f"Hablar con un personaje en {info.name}"
        if kind == "retalk":
            return f"Volver a hablar con un personaje en {info.name}"
        if kind == "item":
            return f"Recoger objeto en {info.name}"
        if kind == "sign":
            return f"Leer cartel en {info.name}"
        if kind == "grass":
            return f"Entrenar en la hierba hasta nv{self.train_level}"
        if kind == "coverage":
            return f"Recorrer {info.name}"
        return f"{kind} en {info.name}"

    def local_targets(self, snap: Snapshot, info: MapInfo, npcs: list[Npc]) -> list[Target]:
        kb = self.kb
        memory = self.world.mem(info.key)
        out: list[Target] = []
        hurt = self.heal_wanted(snap)
        heal_mode = hurt and bool(self.heal_spots)
        probe = hurt and not self.heal_spots  # no known healer: ask the ones behind a counter
        errand = self.return_mode is not None and info.key not in self.return_mode["targets"]
        train = self.training(snap) and not heal_mode and not probe
        boost = self.return_boost(info.key)
        if not heal_mode and not probe:
            boost *= self.detour_boost(info.key)  # the story gate's map: talk to everybody again
        in_gym = info.key == self.gym_goal and not heal_mode and not probe
        if probe:
            for npc in npcs:
                if npc.index not in memory.counter_npcs:
                    continue
                if self.tick - memory.heal_probed.get(npc.index, -10**9) < 1500:
                    continue
                stands = {c: d for c, d in interaction_cells(info, npc.x, npc.y).items()
                          if abs(c[0] - npc.x) + abs(c[1] - npc.y) == 2}
                if stands:
                    out.append(Target(key=("heal_probe", info.key, npc.index), kind="heal_probe", value=4.0,
                                      goals=dict(stands), interact=True, npc=npc.index))
        dead = self.dead_active(info.key)
        for (wx, wy), dest in memory.warps.items():
            used = (wx, wy) in memory.warps_used
            if self.gates.is_locked(("warp", info.key, (wx, wy)), snap.badges):
                continue
            if dead:
                continue  # a dead end's doors lead nowhere new: leave it through a route to a live map
            if dest is not None and not used:
                # The door we arrived through leads back where we came from: nothing to discover.
                arrived = memory.arrivals.get(f"warp:{dest[0]}.{dest[1]}")
                used = arrived is not None and abs(arrived[0] - wx) + abs(arrived[1] - wy) <= 1
            if used:
                continue
            unvisited = dest is None or self.world.mem(dest).visits == 0
            kind = "new_map" if unvisited else "exit"
            # An untried door into a known map can still open an unseen part of it (Gen 1 Route 2 is
            # split in two by Viridian Forest): worth a look, though less than a brand new map.
            value = kb.target_value("new_map") * (1.0 if unvisited else 0.35)
            out.append(Target(key=("warp", info.key, (wx, wy)), kind=kind,
                              value=value * (0.3 if heal_mode or errand else 1),
                              goals={(wx, wy): None}))
        for direction, dest in memory.connections.items():
            if direction in memory.connections_used or self.gates.is_locked(("conn", info.key, direction),
                                                                            snap.badges) or dead:
                continue
            unvisited = self.world.mem(dest).visits == 0
            cells = self.world.crossing_goals(info, direction)  # type: ignore[arg-type]
            if not cells:
                continue
            value = kb.target_value("new_map") if unvisited else 0.08
            out.append(Target(key=("conn", info.key, direction), kind="new_map" if unvisited else "exit",
                              value=value * (0.3 if heal_mode or errand else 1),
                              goals={c: direction for c in cells}))  # type: ignore[misc]
        for npc in npcs:
            stands = interaction_cells(info, npc.x, npc.y)
            if not stands or self.closed_blocker(info.key, npc.index):
                continue
            last = memory.talked.get(npc.index)
            if npc.is_item:
                # A ball still on screen after the story moved on may have become choosable (starters).
                if last is not None and self.progress_events <= last:
                    continue
                kind, value = "item", kb.target_value("item") * (1.0 if last is None else boost)
            elif last is None:
                kind, value = "npc", kb.target_value("npc") * boost
            elif self.progress_events > last:
                importance = 1.0 + min(3.0, memory.talk_gain.get(npc.index, 0.0)) + min(2.0, 0.2 * memory.story)
                kind, value = "retalk", kb.target_value("retalk") * importance * boost
            elif in_gym and not self.is_tabu(("gymtalk", info.key, npc.index)):
                kind, value = "retalk", 0.6 * GYM_NPC_VALUE  # challenge again (lost or interrupted)
            else:
                continue
            if in_gym and not npc.is_item:
                value = max(value, GYM_NPC_VALUE)
            for spot in self.heal_spots:
                if heal_mode and spot["map"] == info.key and spot.get("npc") == npc.index:
                    kind, value = "heal", 5.0
            out.append(Target(key=(kind if kind != "heal" else "npc", info.key, npc.index), kind=kind,
                              value=value * (0.2 if heal_mode and kind != "heal" else 0.3 if errand else 1.0),
                              goals=dict(stands), interact=True, npc=npc.index))
        if heal_mode:
            for spot in self.heal_spots:
                if spot["map"] == info.key and spot.get("npc") is None:
                    out.append(Target(key=("heal", info.key, spot["cell"]), kind="heal", value=5.0,
                                      goals={tuple(spot["cell"]): spot["dir"]}, interact=True))
        for sx, sy in memory.signs:
            if (sx, sy) in memory.signs_read:
                continue
            stands = interaction_cells(info, sx, sy, counters=False)
            if stands:
                out.append(Target(key=("sign", info.key, (sx, sy)), kind="sign", value=kb.target_value("sign"),
                                  goals=dict(stands), interact=True))
        if train and memory.grass:
            out.append(Target(key=("grass", info.key), kind="grass", value=2.0,
                              goals={c: None for c in memory.grass}))
        unvisited_cells = [(int(x), int(y)) for y, x in zip(*np.isin(info.grid, list(PASSABLE)).nonzero())
                           if (int(x), int(y)) not in memory.visited]
        if unvisited_cells and not dead and not self.gates.is_locked(("coverage", info.key), snap.badges):
            if len(unvisited_cells) > 600:
                unvisited_cells = self.rng.sample(unvisited_cells, 600)
            out.append(Target(key=("coverage", info.key), kind="coverage",
                              value=kb.target_value("coverage") * (0.3 if heal_mode or errand else 1.0),
                              goals={c: None for c in unvisited_cells}))
        return out

    def map_pending_value(self, key: MapKey, heal_mode: bool, train: bool, probe: bool = False) -> float:
        memory = self.world.maps.get(key)
        kb = self.kb
        if key == self.gym_goal and not heal_mode and not probe:
            return GYM_VALUE  # the newest gym, team ready: the badge is the next story step
        if memory is None or memory.visits == 0:
            if key in self.dead_now:
                return 0.0  # only reachable through a dead end
            return kb.target_value("new_map") * (0.3 if heal_mode else 1.0)
        if heal_mode:
            return 5.0 if any(s["map"] == key for s in self.heal_spots) else 0.0
        if probe:
            if any(self.tick - memory.heal_probed.get(i, -10**9) >= 1500 for i in memory.counter_npcs):
                return 4.0
            return 0.0
        best = 0.0
        for index, (_, _, _, is_item) in memory.npcs.items():
            if (self.is_tabu(("npc", key, index)) or self.is_tabu(("item", key, index))
                    or self.closed_blocker(key, index)):
                continue
            last = memory.talked.get(index)
            if last is None or (is_item and self.progress_events > last):
                best = max(best, kb.target_value("item" if is_item else "npc"))
            elif self.progress_events > last and not is_item and not self.is_tabu(("retalk", key, index)):
                importance = 1.0 + min(3.0, memory.talk_gain.get(index, 0.0)) + min(2.0, 0.2 * memory.story)
                best = max(best, kb.target_value("retalk") * importance * self.return_boost(key))
        dead = key in self.dead_now
        for cell, dest in memory.warps.items():
            if (cell not in memory.warps_used and dest is None and not self.is_tabu(("warp", key, cell)) and not dead
                    and not self.gates.is_locked(("warp", key, cell), self.cur_badges)):
                best = max(best, kb.target_value("new_map"))
        if train and memory.grass:
            best = max(best, 2.0)
        if (not dead and memory.visited and memory.walkable and len(memory.visited) < 0.5 * memory.walkable
                and not self.is_tabu(("coverage", key))
                and not self.gates.is_locked(("coverage", key), self.cur_badges)):
            best = max(best, kb.target_value("coverage"))
        return best

    @staticmethod
    def frontier_factor(rank: int | None, count: int) -> float:
        """Depth-first bias: pending work in recently discovered maps is worth more than in old ones.

        The story moves forward, so the newest region (rank count-1, or a map never entered) gets x2
        and the first maps of the game x0.4. Without it, cheap leftovers near the start (a locked
        door, an optional dead end) keep pulling the agent back across the whole map graph."""
        if rank is None or count <= 1:
            return 2.0
        return 0.4 + 1.6 * rank / (count - 1)

    def remote_target(self, snap: Snapshot, info: MapInfo, dist: dict[Cell, int]
                      ) -> tuple[float, Target, Cell] | None:
        entry: str | None = getattr(self, "entry", None)
        if not hasattr(self, "visit_links"):
            self.visit_links = {}
        # Map data is loaded once settle_until has passed: note unreachable exits right away, or a
        # split map (Route 2) whose far exit is the plan gets left before anything is learned.
        settled = self.came_from is not None and self.tick >= self.settle_until
        self.unreached_exits = []
        self.unreached_keys = {}
        unreached, closed = self.unusable_exits(snap, info, dist, entry, settled)
        shut = self.shut_exits(snap.badges)
        routes = self.world.route(info.key, entry=entry, skip=unreached, closed=closed, shut=shut)
        if self.gym_goal is not None and self.gym_goal != info.key:
            self.gym_cost = int(routes[self.gym_goal][0]) if self.gym_goal in routes else None
        spots = [routes[tuple(s["map"])][0] for s in self.heal_spots if tuple(s["map"]) in routes]
        self.heal_cost = int(min(spots)) if spots else None
        hurt = self.heal_wanted(snap)
        heal_mode = hurt and bool(self.heal_spots)
        probe = hurt and not self.heal_spots and any(m.counter_npcs for m in self.world.maps.values())
        train = self.train_level > 0 and not probe
        best: tuple[float, Target, Cell] | None = None
        back_via = None  # first hop of the way back to the map we just came from
        if self.came_from is not None and self.came_from[0] in routes and self.tick - self.came_from[1] < BACKTRACK_TICKS:
            back_via = routes[self.came_from[0]][1]
        order: dict[MapKey, int] = {k: i for i, k in enumerate(self.world.visited_maps)}
        parents_of: dict[MapKey, list[MapKey]] = {}
        for k, m in self.world.maps.items():
            if k in order:
                for dest in {*m.warps.values(), *m.connections.values()}:
                    if dest is not None and dest not in order:
                        parents_of.setdefault(dest, []).append(k)
        for known, parents in parents_of.items():
            order[known] = max(order[k] for k in parents)  # never entered: as recent as its newest visited parent
        self.refresh_dead(parents_of)
        for key, (cost, via) in routes.items():
            if key == info.key or via is None or self.is_tabu(("route", key)):
                continue
            kind, data = via
            value = self.map_pending_value(key, heal_mode, train, probe)
            detour_dest = (self.detour is not None and key == self.detour["dest"] and not heal_mode and not probe
                           and self.detour_active())
            if detour_dest:
                value = max(value, DETOUR_VALUE)
            if value <= 0:
                continue
            goals = self.hop_goals(info, via)
            reach = [(dist[c], c) for c in goals if c in dist]
            if not reach:
                continue  # the first hop was checked in unusable_exits: only a stale plan gets here
            d, goal = min(reach)
            score = 0.6 * value / (1.0 + (d + cost) / 30.0)  # finish the local frontier first
            if not heal_mode:
                score *= self.frontier_factor(order.get(key), len(self.world.visited_maps))
            if self.return_mode is not None and key in self.return_mode["targets"]:
                score *= self.return_boost(key)  # a quest item is waiting to be delivered there
            if detour_dest:
                score *= DETOUR_BOOST  # the story gate: independent of the story_return belief
            elif (self.fresh is not None and self.fresh[0] == info.key and self.tick < self.fresh[1]
                  and not heal_mode and not probe):
                score *= FRESH_DAMP  # first look at a new map (Slowpoke Well): its own NPCs / doors first
            if self.plan is not None and key == self.plan["dest"]:
                score *= PLAN_BONUS  # keep going where we were already heading
            if (back_via is not None and via == back_via and (self.plan is None or key != self.plan["dest"])
                    and not heal_mode and not (self.return_mode is not None and key in self.return_mode["targets"])):
                score *= BACKTRACK_FACTOR  # we just left that map for a reason: finish this one first
            if best is None or score > best[0]:
                target = Target(key=("route", key), kind="route", value=value, goals=goals,
                                label=f"Viajar a {self.ad.map_name(key)}"
                                + (" para curar" if heal_mode else " para buscar quien cure" if probe else ""),
                                via=("warp", info.key, data) if kind == "warp" else ("conn", info.key, data))
                best = (score, target, goal)
        return best

    def hop_goals(self, info: MapInfo, via: tuple[str, Any]) -> dict[Cell, Direction | None]:
        """Cells that take ``via`` (a warp cell, or the edge cells of a map connection) with the key to press."""
        kind, data = via
        if kind == "warp":
            return {data: None}
        return {c: data for c in self.world.crossing_goals(info, data)}

    def unusable_exits(self, snap: Snapshot, info: MapInfo, dist: dict[Cell, int], entry: str | None,
                       settled: bool) -> tuple[set[tuple[str, Any]], set[tuple[str, Any]]]:
        """Exits of this map the route planner must not use: (no path from here, tabu or locked by a guard).

        Also where the link graph learns: an exit no path reaches from the way we came in (the far half of
        a split map) is noted once per visit."""
        out: set[tuple[str, Any]] = set()
        closed: set[tuple[str, Any]] = set()
        for _, via in self.world.edges(info.key):
            kind, data = via
            door = ("warp", info.key, data) if kind == "warp" else ("conn", info.key, data)
            if self.is_tabu(door) or self.gates.is_locked((kind, info.key, data), snap.badges):
                closed.add(via)
                continue
            goals = self.hop_goals(info, via)
            if any(c in dist for c in goals):
                self.npc_shut.pop(door, None)
                if not self.visit_links.get(via):
                    self.world.note_link(info.key, entry, via, True)
                    self.visit_links[via] = True
                continue
            out.add(via)
            if via not in self.visit_links and settled:
                self.visit_links[via] = False
                if self.fog_only_block(info, snap, goals):
                    continue  # remembered (maybe stale) NPCs close the way, not a wall: learn nothing
                if self.npc_walled(info, snap, goals):
                    self.npc_shut[door] = self.tick  # a standing NPC, not a wall: shut for now, from every map
                self.world.note_link(info.key, entry, via, False)  # once per visit: NPCs move away
                if self.world.link_blocked(info.key, entry, via):
                    self.log(f"{self.ad.map_name(info.key)}: salida {kind} {data} inalcanzable desde esta entrada")
            self.unreached_exits.append(goals)
            self.unreached_keys[door] = goals
        return out, closed

    def npc_walled(self, info: MapInfo, snap: Snapshot, goals: dict[Cell, Direction | None]) -> bool:
        """True when ``goals`` are reachable once the standing NPCs are ignored (a person in the doorway)."""
        cell = (snap.x, snap.y)
        dist, _ = bfs(info, cell, self.world.blocked_cells(info.key) - {cell}, set(goals))
        return any(c in dist for c in goals)

    def fog_only_block(self, info: MapInfo, snap: Snapshot, goals: dict[Cell, Direction | None]) -> bool:
        """True when ``goals`` are reachable once the remembered-but-unlisted (fogged) NPCs are ignored.

        A ghost left in the fog memory (an emote bubble, a trainer that walked off) must not teach the
        link graph that an exit is walled off: Route 30 -> Route 31 was written off that way."""
        cell = (snap.x, snap.y)
        walkers = self.world.wanderers(info.key)
        blocked = (self.world.blocked_cells(info.key) | {(n.x, n.y) for n in self.ad.npcs()
                                                            if n.index not in walkers}) - {cell}
        dist, _ = bfs(info, cell, blocked, set(goals))
        return any(c in dist for c in goals)

    def execute(self, target: Target, goal: Cell, snap: Snapshot, info: MapInfo) -> None:
        direction = target.goals.get(goal)
        memory = self.world.mem(info.key)
        if target.interact and direction is not None:
            if target.kind == "unblock" and not self.note_unblock(info, target):
                self.target = None  # waited for scripted movement: look at the corridor again
                return
            self.ad.face_and_press(direction)
            opened = False
            for _ in range(4):  # Gen 2 script objects open their text box ~7 frames after A
                self.ad.wait(4)
                opened = self.ad.dialog_open() or self.ad.in_battle()
                if opened:
                    break
            self.last_talk = {"map": info.key, "npc": target.npc, "cell": goal, "dir": direction, "tick": self.tick}
            if target.kind == "sign":
                memory.signs_read.add(target.key[2])
            elif target.npc is not None:
                npc_pos = memory.npcs.get(target.npc)
                if npc_pos is not None and abs(goal[0] - npc_pos[0]) + abs(goal[1] - npc_pos[1]) == 2:
                    memory.counter_npcs.add(target.npc)
                if target.kind == "heal_probe":
                    memory.heal_probed[target.npc] = self.tick
                if info.key == self.gym_goal:
                    self.set_tabu(("gymtalk", info.key, target.npc), GYM_RETALK_TICKS)
                if opened:
                    memory.talked[target.npc] = self.progress_events
                else:
                    self.bad_goals[(target.key, goal)] = self.bad_goals.get((target.key, goal), 0) + 1
                    if self.bad_goals[(target.key, goal)] >= 2:
                        memory.talked[target.npc] = self.progress_events
            if opened:
                self.stats["talks"] += 1
            if target.kind == "unblock":
                self.after_unblock_talk(info, target)
            self.completed = (target.kind, self.tick)
            self.target = None
            return
        if target.kind in ("coverage", "grass"):
            if target.kind == "grass":
                options = [d for d in DIRECTIONS
                           if (goal[0] + DELTAS[d][0], goal[1] + DELTAS[d][1]) in memory.grass]
                if options:
                    self.do_walk(self.rng.choice(options), snap, info, target)
                    return
            self.target = None
            return
        tkey = target.via or target.key   # failures belong to the transition, not to the destination
        tries = self.push_tries.get(tkey, 0)
        self.push_tries[tkey] = tries + 1
        limit = 14 if direction is not None else 6
        if tries >= limit:
            fails = self.fail_count.get(tkey, 0) + 1
            self.fail_count[tkey] = fails
            self.log(f"No se pudo usar {target.describe()}: tabu (fallo {fails})")
            if tkey[0] == "warp":
                dest = memory.warps.get(tkey[2])
                if dest is not None:
                    self.gym_lock(dest, snap.badges)
            self.set_tabu(tkey, 3000 * 2 ** min(fails - 1, FAIL_TABU_DOUBLINGS))  # a dead end stays dead longer
            self.set_tabu(target.key, 1500)
            self.push_tries.pop(tkey, None)
            self.target = None
            return
        if direction is not None:
            outcome = self.do_walk(direction, snap, info, target)
            if outcome in ("blocked", "turned", "timeout"):
                self.bad_goals[(target.key, goal)] = self.bad_goals.get((target.key, goal), 0) + 2
            return
        # On a warp cell that did not fire: push toward the nearest map edge first.
        x, y = goal
        order = sorted(DIRECTIONS, key=lambda d: {"up": y, "down": info.height - 1 - y, "left": x,
                                                  "right": info.width - 1 - x}[d])
        self.do_walk(order[tries % 4], snap, info, target)

    def do_walk(self, direction: Direction, snap: Snapshot, info: MapInfo, target: Target | None = None) -> str:
        self.last_walk = (info.key, (snap.x, snap.y), direction, self.tick)
        outcome = self.ad.walk(direction)
        if outcome == "blocked":
            same = self.frozen[0] == (info.key, snap.x, snap.y)
            self.frozen = ((info.key, snap.x, snap.y), self.frozen[1] + 1 if same else 1, self.frozen[2] | {direction}
                           if same else {direction})
        elif outcome not in ("turned", "timeout"):
            self.frozen = (None, 0, set())
        if outcome in ("blocked", "turned", "timeout"):
            self.stats["walk_blocked"] += 1
            dx, dy = DELTAS[direction]
            dest = (snap.x + dx, snap.y + dy)
            key = (info.key, dest)
            self.walk_fail[key] = self.walk_fail.get(key, 0) + 1
            if self.walk_fail[key] >= 3 and info.inside(*dest):
                self.world.mem(info.key).blocked[dest] = self.tick + 600
                self.walk_fail[key] = 0
        return outcome

    def random_step(self, snap: Snapshot, info: MapInfo) -> None:
        self.stats["random_steps"] += 1
        direction = self.rng.choice(DIRECTIONS)
        self.do_walk(direction, snap, info)

    # ================================================================== anti-stuck
    def note_blind_talk(self, info: MapInfo, snap: Snapshot, direction: Direction) -> None:
        """An anti-stuck 'interact around' opened a dialog: remember it like a planned talk, so a heal
        that follows (the nurse behind the counter) is learned as a heal spot instead of 'other'."""
        self.last_talk = {"map": info.key, "npc": None, "cell": (snap.x, snap.y), "dir": direction,
                          "tick": self.tick}

    def anti_stuck(self, snap: Snapshot, info: MapInfo) -> bool:
        if self.frozen[1] >= FROZEN_WALKS and len(self.frozen[2]) == len(DIRECTIONS):
            # Every direction refused from the same cell: a script holds the player (choose a
            # starter, answer someone). Interact with what is around instead of waiting for a stall.
            self.frozen = (None, 0, set())
            self.stats["frozen"] = self.stats.get("frozen", 0) + 1
            self.log("Movimiento bloqueado en todas las direcciones: interactuar alrededor")
            for direction in DIRECTIONS:
                self.ad.face_and_press(direction)
                self.ad.wait(12)
                if self.ad.dialog_open() or self.ad.in_battle():
                    self.note_blind_talk(info, snap, direction)
                    return True
            self.ad.press("B", 4, 8)
            return True
        stall = self.tick - max(self.progress_tick, self.weak_tick)
        story_stall = self.tick - self.progress_tick
        level = 0
        if stall > 2500 or story_stall > 12000:
            level = 3
        elif stall > 900:
            level = 2
        elif stall > 300:
            level = 1
        if level <= self.stuck_level:
            return False
        if self.stuck_open is None:
            self.stats["stalls"] += 1
            self.stuck_open = {"start_tick": self.tick, "start_frame": self.ad.frame_count,
                               "map": self.ad.map_name(snap.map), "cell": [snap.x, snap.y]}
        self.stuck_level = level
        if level == 1:
            self.log("Atasco nivel 1: objetivo actual a la lista tabu")
            if self.target is not None:
                self.set_tabu(self.target.key, 2000)
            self.target = None
            return False
        if level == 2:
            self.log("Atasco nivel 2: interactuar alrededor y rafaga aleatoria")
            for direction in DIRECTIONS:
                self.ad.face_and_press(direction)
                self.ad.wait(10)
                if self.ad.dialog_open() or self.ad.in_battle():
                    self.note_blind_talk(info, snap, direction)
                    return True
            for _ in range(24):
                self.ad.walk(self.rng.choice(DIRECTIONS))
                if self.ad.dialog_open() or self.ad.in_battle():
                    break
            self.stats["random_steps"] += 24
            for key in list(self.world.mem(info.key).talked):
                self.world.mem(info.key).talked[key] = -1  # allow re-talking everyone here
            return True
        if self.unresolved_quest and self.return_mode is None and snap.bag:
            held = {item for item, _ in snap.bag}
            items = [i for i in self.unresolved_quest if i in held]
            self.unresolved_quest = None
            if items:  # the quest item is still unused: the delivery is the most likely way forward
                self.log("Atasco nivel 3: reintentar la entrega del objeto de mision")
                self.start_return_mode(snap, items)
                self.progress_tick = self.weak_tick = self.tick
                self.stuck_level = 0
                return True
        self.log("Atasco nivel 3: recargar el ultimo estado bueno")
        # Stuck level 3 again in the same map with no story gain in between: the map holds nothing for us.
        # (Not the amnesty below: it lifts tabus, which is how a dead end's doors came back into play.)
        if self.stall3_mark != self.strong_events:
            self.stall3.clear()
            self.stall3_mark = self.strong_events
        self.stall3[snap.map] = self.stall3.get(snap.map, 0) + 1
        if self.stall3[snap.map] >= DEAD_STALLS and not self.world.mem(snap.map).connections:
            self.mark_dead({snap.map}, "atascos repetidos sin avance")  # (open world has a frontier of its own)
        if self.target is not None:
            self.set_tabu(self.target.key, 6000)
        if self.lastgood is not None:
            self.ad.load_state(self.lastgood)
            self.stats["reloads"] += 1
        self.rng.seed(self.tick)
        for memory in self.world.maps.values():
            for key in list(memory.talked):
                memory.talked[key] = -1
            memory.blocked.clear()
        self.bad_goals.clear()
        self.push_tries.clear()
        self.amnesty("atasco nivel 3")
        self.progress_tick = self.weak_tick = self.tick
        self.stuck_level = 0
        self.target = None
        self.plan = None
        self.prev = None
        self.gates.cancel()
        return True

    def amnesty(self, why: str) -> int:
        """Forget long tabus and exit failure counts: they were earned under other conditions.

        A door that failed a few times (a dead door cell next to a working one, an NPC in the way, one badge
        fewer) gets tabu for up to 24000 ticks; when every road out of a region is tabu like that the agent
        wanders 'without reachable targets' for ever. New badge and stuck level 3 lift them. Guard locks
        (:class:`GateTracker`) are untouched: they expire by themselves with the next badge."""
        lifted = [k for k, until in self.tabu.items() if until - self.tick > AMNESTY_KEEP]
        for key in lifted:
            del self.tabu[key]
        cleared = len(self.fail_count)
        self.fail_count.clear()
        self.walk_fail.clear()
        for memory in self.world.maps.values():
            memory.blocked.clear()
        if lifted or cleared:
            self.stats["amnesties"] = self.stats.get("amnesties", 0) + 1
            self.log(f"Amnistia ({why}): {len(lifted)} tabus y {cleared} fallos de salida olvidados")
        return len(lifted)

    # ================================================================== persistence / reporting
    MEMORY_FIELDS = ("world", "tick", "heal_spots", "milestones", "flags", "return_mode", "unresolved_quest",
                     "stats", "timeline", "progress", "progress_events", "train_level", "stuck_log",
                     "stuck_events", "tabu", "fail_count", "gyms_cleared", "gym_locked", "gym_need", "gates", "detour", "blockers",
                     "dead_maps")

    def save_state_file(self, name: str) -> None:
        """Savestate plus the agent's memory (map graph, heal spots, quests) so a run can resume as itself."""
        try:
            (self.run_dir / f"{name}.state").write_bytes(self.ad.save_state())
            memory = {f: getattr(self, f) for f in self.MEMORY_FIELDS if hasattr(self, f)}
            (self.run_dir / f"{name}.mem").write_bytes(pickle.dumps(memory))
        except (OSError, pickle.PicklingError, TypeError):
            pass

    def load_memory(self, path: Path) -> bool:
        """Restore what :meth:`save_state_file` wrote next to a savestate (``<name>.mem``)."""
        try:
            memory = pickle.loads(path.read_bytes())
        except (OSError, pickle.UnpicklingError, EOFError, AttributeError):
            return False
        for name, value in memory.items():
            if name in self.MEMORY_FIELDS:
                setattr(self, name, value)
        self.world.tick = self.tick
        self.progress_tick = self.weak_tick = self.tick
        self.log(f"Memoria restaurada: {len(self.world.visited_maps)} mapas, {len(self.milestones)} hitos")
        return True

    def merge_kb(self) -> None:
        """Write this run's knowledge to its KB file, but only when a new milestone was reached (or always)."""
        if self.kb_save == "never" or (self.kb_save == "milestone" and len(self.milestones) <= self.kb_saved_milestones):
            return
        self.kb_saved_milestones = len(self.milestones)
        self.kb.games.setdefault(self.ad.key, {})
        self.kb.games[self.ad.key].update({"milestones": sorted(self.milestones), "frames": self.ad.frame_count})
        self.kb.save()

    def checkpoint(self) -> None:
        self.kb.games.setdefault(self.ad.key, {})
        self.kb.games[self.ad.key].update({"runs": self.kb.games[self.ad.key].get("runs_base", 0) + 1,
                                           "milestones": sorted(self.milestones), "frames": self.ad.frame_count,
                                           "maps": len(self.world.visited_maps), "sequence": self.sequence})
        if self.kb_save == "always":
            self.kb.save()
        self.save_state_file("latest")
        (self.run_dir / "report.json").write_text(json.dumps(self.report(), indent=1, ensure_ascii=False,
                                                             default=str), encoding="utf-8")

    def report(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "game": self.ad.key, "generation": self.ad.generation,
                "sequence": self.sequence, "frames": self.ad.frame_count, "ticks": self.tick,
                "wall_s": round(time.time() - self.start_wall, 1), "milestones": self.milestones,
                "stats": self.stats, "maps_visited": len(self.world.visited_maps),
                "maps": {self.ad.map_name(k): m.to_json() for k, m in self.world.maps.items() if m.visits},
                "stuck_episodes": self.stuck_log[-50:], "open_stuck": self.stuck_open,
                "cycle_events": self.stuck_events[-50:],
                "map_settle": {"waits": self.ad.settle_waits, "timeouts": self.ad.settle_timeouts},
                "heal_spots": [{"map": self.ad.map_name(s["map"]), "cell": s["cell"]} for s in self.heal_spots],
                "inherited": self.inherited, "knowledge": self.kb.summary(), "brain": self.brain_name,
                "use_textbook": self.use_textbook, "use_brain": self.use_brain, "firsts": self.firsts,
                "train_level": self.train_level, "timeline": self.timeline}

    def status(self) -> dict[str, Any]:
        snap = self.prev
        now = time.time()
        mark_t, mark_f = self._fps_mark
        if now - mark_t >= 2.0:
            self.fps = (self.ad.frame_count - mark_f) / (now - mark_t)
            self._fps_mark = (now, self.ad.frame_count)
        party = []
        battle: dict[str, Any] | None = None
        if snap is not None:
            party = [{"species": m.name, "level": m.level, "hp": m.hp, "max_hp": m.max_hp, "types": list(m.types),
                      "status": m.status, "moves": [{"name": mv.name, "type": mv.type, "power": mv.power,
                                                     "pp": mv.pp} for mv in m.moves]} for m in snap.party]
            if snap.battle is not None and self.battle is not None:
                me, enemy = snap.battle.me, snap.battle.enemy
                battle = {"kind": snap.battle.kind,
                          "me": {"species": me.name, "level": me.level, "hp": me.hp, "max_hp": me.max_hp,
                                 "types": list(me.types)} if me else None,
                          "enemy": {"species": enemy.name, "level": enemy.level, "hp": enemy.hp,
                                    "max_hp": enemy.max_hp, "types": list(enemy.types)} if enemy else None,
                          "choice": self.battle.get("choice"), "reason": self.battle.get("reason"),
                          "effectiveness": self.battle.get("eff"), "scores": self.battle.get("scores", {})}
        return {"kind": "universal", "game": self.ad.key, "generation": self.ad.generation,
                "agent": f"ARES-U universal (sin campana; combate: {self.brain_name})", "sequence": self.sequence,
                "frames": self.ad.frame_count, "fps": round(self.fps, 1), "badges": snap.badges if snap else 0,
                "milestones": [name for name, _ in sorted(self.milestones.items(), key=lambda kv: kv[1]["frame"])],
                "milestone_frames": {k: v["frame"] for k, v in self.milestones.items()},
                "maps_visited": len(self.world.visited_maps),
                "map": self.ad.map_name(snap.map) if snap else "", "position": [snap.x, snap.y] if snap else [],
                "money": snap.money if snap else 0, "party": party, "goal": self.goal, "battle": battle,
                "stats": {**self.stats, "progress": round(self.progress, 1), "stuck_level": self.stuck_level,
                          "train_level": self.train_level},
                "knowledge": {"inherited": self.inherited, "items": self.kb.summary(),
                              "type_chart_learned": len(self.kb.types)},
                "events": list(self.events)[-20:]}

    def publish(self) -> None:
        self.last_publish = time.time()
        if not self.publish_enabled:
            return
        try:
            from core.live_status import publish

            publish(self.run_id, self.status(), frame=self.ad.framebuffer())
        except Exception as exc:  # noqa: BLE001 - live view must never stop the run
            if self.tick % 500 == 0:
                print(f"publish failed: {exc}")
