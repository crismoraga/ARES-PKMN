"""Task T2 ("exploration"): from the state T1 ends in, how much of the world does the pixel agent uncover?

Start state. A T1 result (or bare manifest) carries a replayable button log from ``power_on`` and
``frames_to_success``. T2 replays that log entry by entry until ``env.frame_count >= frames_to_success`` (every log
entry advances ``frame_count`` by exactly its own frames: ``p`` hold+release, ``t`` hold+release, ``w`` frames; the T1
loop stops right after the step that confirms success, so the cut falls exactly on an entry boundary and
``start_frames == frames_to_success``). The replay is deterministic, so the start is *derived*, never stored: the
result records the identity (sha256) of the source manifest, the number of entries applied and the frame hash at the
cut (compared with the source's own checkpoint when it has one). The savestate bytes of that start are kept in an
in-process dict only (``_STATE_CACHE``; nothing is written next to a ROM) and can be reloaded with ``use_cache=True``.
CAVEAT: the cache is OFF by default. The mGBA ``load_state`` does not restore the video buffer, so the first
observation after a load differs from the replayed one (checked on rojo) and the agent then takes a different path:
a cache hit is a valid start state but NOT bit-identical to the replay, and its manifest (T1 log + T2 log) does not
reproduce the run. Only the replay path (default) yields a verifiable manifest.

Then a fresh ``PixelAgent(kb, platform, seed, learn=True)`` drives the game through :class:`AgentView` for ``budget``
frames (counted from the start state). The referee (RAM reader, scoring side of the wall) is polled after every agent
step; :class:`T2Meter` does the accounting:

* ``tiles``: distinct ``(map_id, x, y)`` over valid, not-in-battle snapshots;
* ``maps``: distinct ``map_id`` over the same snapshots; ``map_changes``: transitions between consecutive such
  snapshots (a battle or an invalid reading in between does not break the chain);
* ``battles``: rising edges of ``in_battle`` over valid snapshots (the first valid snapshot is the baseline);
* ``battle_frames``: frames between two polls whose earlier poll was a valid in-battle snapshot (left-rectangle rule);
  ``invalid_frames`` is the same for earlier polls that were invalid/unreadable (not measurable).

The referee marks some fields best-effort (``snapshot.unverified``); the union over the run is reported as
``unverified_fields`` and its intersection with the scored fields as ``scored_fields_unverified``.

The result's ``manifest`` is a full from-``power_on`` manifest (T1 prefix log + T2 log) with two checkpoints (the cut
and the end), verifiable with :func:`ares_u.pixel.record.verify`; ``t2_log`` is the T2 segment alone.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ares_u.gal.games import game as game_spec
from ares_u.pixel.agent import AGENT_VERSION, PixelAgent
from ares_u.pixel.env import PixelEnv, referee_handle, rom_sha256
from ares_u.pixel.kb import KnowledgeBase
from ares_u.pixel.record import checkpoint, new_manifest
from ares_u.pixel.referee import RefereeSnapshot, referee_for
from ares_u.pixel.tasks import AgentView

DEFAULT_BUDGET = {"gb": 30_000, "gbc": 30_000, "gba": 30_000, "nds": 15_000}
SCORED_FIELDS = frozenset({"map_id", "x", "y", "in_battle"})
CURVE_EVERY = 1000   # frames between two points of the discovery curve
TRACE_LIMIT = 300    # map-change trace entries kept in the result

Pos = tuple[tuple[int, ...], int, int]


# --------------------------------------------------------------------------------------------- metric accounting
class T2Meter:
    """Pure accounting of exploration metrics from ``(frame, snapshot)`` polls (no emulator, no referee)."""

    def __init__(self, start_frame: int = 0, curve_every: int = CURVE_EVERY) -> None:
        self.start_frame = start_frame
        self.curve_every = curve_every
        self.tiles: set[Pos] = set()
        self.maps: set[tuple[int, ...]] = set()
        self.map_changes = 0
        self.battles = 0
        self.battle_frames = 0
        self.invalid_frames = 0
        self.polls = 0
        self.valid_polls = 0
        self.field_polls = 0      # valid and not in battle (the polls that count for tiles)
        self.read_errors = 0
        self.unverified: set[str] = set()
        self.curve: list[list[int]] = []   # [frames since start, tiles, maps]
        self.map_trace: list[list[Any]] = []   # [frames since start, map_id] at every map change
        self._last_frame = start_frame
        self._last_state: bool | None = None   # in_battle of the previous poll; None = invalid/unreadable/no poll
        self._prev_battle: bool | None = None  # in_battle of the last *valid* snapshot
        self._last_map: tuple[int, ...] | None = None
        self._next_curve = curve_every

    def update(self, frame: int, snap: RefereeSnapshot | None) -> None:
        """Account one poll at env frame ``frame``; ``snap`` None = the referee raised (unreadable RAM)."""
        self.polls += 1
        dt = max(0, frame - self._last_frame)
        if self._last_state is True:
            self.battle_frames += dt
        elif self._last_state is None:
            self.invalid_frames += dt
        self._last_frame = frame
        rel = frame - self.start_frame
        if snap is None:
            self.read_errors += 1
            self._last_state = None
        else:
            self.unverified.update(snap.unverified)
            if not snap.valid:
                self._last_state = None
            else:
                self.valid_polls += 1
                self._last_state = bool(snap.in_battle)
                if snap.in_battle and self._prev_battle is False:
                    self.battles += 1
                self._prev_battle = bool(snap.in_battle)
                if not snap.in_battle:
                    self.field_polls += 1
                    mid = tuple(int(v) for v in snap.map_id)
                    if self._last_map is not None and mid != self._last_map:
                        self.map_changes += 1
                        if len(self.map_trace) < TRACE_LIMIT:
                            self.map_trace.append([rel, list(mid)])
                    self._last_map = mid
                    self.maps.add(mid)
                    self.tiles.add((mid, int(snap.x), int(snap.y)))
        while rel >= self._next_curve:
            self.curve.append([self._next_curve, len(self.tiles), len(self.maps)])
            self._next_curve += self.curve_every

    def metrics(self) -> dict[str, Any]:
        return {
            "tiles": len(self.tiles), "maps": len(self.maps), "map_changes": self.map_changes,
            "battles": self.battles, "battle_frames": self.battle_frames, "invalid_frames": self.invalid_frames,
            "polls": self.polls, "valid_polls": self.valid_polls, "field_polls": self.field_polls,
            "read_errors": self.read_errors,
            "unverified_fields": sorted(self.unverified),
            "scored_fields_unverified": sorted(self.unverified & SCORED_FIELDS),
            "maps_visited": sorted(list(m) for m in self.maps),
            "curve": [list(p) for p in self.curve], "map_trace": [list(p) for p in self.map_trace],
        }


# --------------------------------------------------------------------------------------------- start state
@dataclass(frozen=True)
class StartState:
    """The T2 start: a savestate (in-process cache) plus how it was derived."""
    state: bytes
    frames: int
    entries: int
    frame_hash: str


# (game, backend, source manifest sha256, start frames) -> StartState. In memory only.
_STATE_CACHE: dict[tuple[str, str, str, int], StartState] = {}


def manifest_sha256(manifest: Mapping[str, Any]) -> str:
    """Identity of a source manifest: sha256 of its canonical JSON."""
    body = {k: (list(map(list, v)) if k == "log" else v) for k, v in manifest.items()}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def split_t1(t1: Mapping[str, Any], start_frames: int | None = None) -> tuple[dict[str, Any], int, dict[str, Any]]:
    """``(manifest, frames_to_success, t1_info)`` of a T1 result dict (has ``manifest``) or a bare manifest
    (has ``log``; then ``start_frames`` is required)."""
    if "manifest" in t1:
        manifest = dict(t1["manifest"])
        frames = start_frames if start_frames is not None else t1.get("frames_to_success")
        info = {k: t1.get(k) for k in ("success", "frames_to_success", "kb_in_sha", "kb_out_sha", "agent_version", "seed")}
    elif "log" in t1:
        manifest = dict(t1)
        frames = start_frames
        info = {}
    else:
        raise ValueError("t1 is neither a T1 result (no 'manifest') nor a manifest (no 'log')")
    if frames is None:
        raise ValueError("the T1 run did not succeed (frames_to_success is null): there is no T2 start state")
    if manifest.get("start") != "power_on":
        raise ValueError(f"source manifest start {manifest.get('start')!r} is not replayable from power_on")
    if any(entry[0] == "L" for entry in manifest["log"]):
        raise ValueError("source manifest log loads a savestate: not replayable from power_on")
    return manifest, int(frames), info


def replay_prefix(env: Any, log: Sequence[Sequence[Any]], stop_frames: int) -> int:
    """Apply ``log`` entries to ``env`` until ``env.frame_count >= stop_frames``; returns the entries applied.
    ``ValueError`` if the log ends first."""
    applied = 0
    for entry in log:
        if env.frame_count >= stop_frames:
            break
        env.apply(entry)
        applied += 1
    if env.frame_count < stop_frames:
        raise ValueError(f"the log ends at frame {env.frame_count}, before the requested start frame {stop_frames}")
    return applied


def _start_env(game: str, manifest: Mapping[str, Any], start_frames: int, seed: int, nds_backend: str | None,
               use_cache: bool) -> tuple[PixelEnv, StartState, bool, int]:
    """Env positioned at the T2 start. Returns ``(env, start, from_cache, log_start)`` where ``log_start`` is the
    index in ``env.log`` where the T2 segment begins."""
    backend = str(manifest.get("backend") or "")
    pick = backend if backend not in ("", "mgba") else None
    if nds_backend is not None and pick is not None and nds_backend != pick:
        raise ValueError(f"nds_backend {nds_backend!r} differs from the source manifest's {pick!r}: the log would not reproduce")
    env = PixelEnv(game, nds_backend=nds_backend or pick, seed=seed)
    try:
        digest = rom_sha256(env.spec)
        if digest != manifest.get("rom_sha256"):
            raise ValueError(f"ROM sha256 differs: manifest {str(manifest.get('rom_sha256'))[:12]}, local {digest[:12]}")
        key = (game, env.backend, manifest_sha256(manifest), start_frames)
        hit = _STATE_CACHE.get(key) if use_cache else None
        if hit is not None:
            env.load_state(hit.state)
            env.frame_count = hit.frames  # the loaded state sits at the cut; keep the clock honest
            return env, hit, True, len(env.log)
        entries = replay_prefix(env, manifest["log"], start_frames)
        start = StartState(env.save_state() if use_cache else b"", env.frame_count, entries, env.frame_hash())
        if use_cache:
            _STATE_CACHE[key] = start
        return env, start, False, len(env.log)
    except BaseException:
        env.close()
        raise


# --------------------------------------------------------------------------------------------- the task
def run_t2(game: str, t1: Mapping[str, Any], kb: KnowledgeBase, seed: int, budget: int | None = None,
           learn: bool = True, nds_backend: str | None = None, kb_out: str | Path | None = None,
           start_frames: int | None = None, use_cache: bool = False) -> dict[str, Any]:
    """Run T2 from the state T1 ends in. ``result["kb"]`` is the (updated when ``learn``) KB object (drop it before
    JSON-dumping the result)."""
    t0 = time.time()
    console = game_spec(game).console
    budget = DEFAULT_BUDGET[console] if budget is None else int(budget)
    source, cut, t1_info = split_t1(t1, start_frames)
    if source.get("game") != game:
        raise ValueError(f"source manifest is for {source.get('game')!r}, not {game!r}")
    kb_in_sha = kb.sha256()
    env, start, from_cache, log_start = _start_env(game, source, cut, seed, nds_backend, use_cache)
    try:
        src_cp = next((c for c in source.get("checkpoints", []) if int(c["frame"]) == start.frames), None)
        start_verified: bool | None = None if src_cp is None else str(src_cp["frame_hash"]) == start.frame_hash
        agent = PixelAgent(kb, env.console, seed, learn=learn)
        view = AgentView(env)
        referee = referee_for(game)
        meter = T2Meter(start_frame=start.frames)

        def poll() -> None:
            try:
                snap: RefereeSnapshot | None = referee.snapshot(referee_handle(env))
            except Exception:  # an unreadable RAM is an invalid reading, not a crash of the run
                snap = None
            meter.update(env.frame_count, snap)

        poll()
        while env.frame_count - start.frames < budget:
            agent.step(view)
            poll()
        frames_used = env.frame_count - start.frames
        if learn:
            agent.kb.credit(game, frames_used, kb_in_sha)
        if kb_out is not None:
            agent.kb.save(kb_out)
        t2_log = [list(entry) for entry in env.log[log_start:]]
        start_cp = {"frame": start.frames, "frame_hash": start.frame_hash}
        manifest = new_manifest(game, rom_sha256(env.spec), [*map(list, source["log"][:start.entries]), *t2_log],
                                seed=seed, agent_version=AGENT_VERSION, backend=env.backend,
                                checkpoints=[start_cp, checkpoint(env)])
        result: dict[str, Any] = {
            "task": "t2", "game": game, "seed": seed, "platform": env.console, "learn": learn,
            "agent_version": AGENT_VERSION, "budget": budget, "frames_used": frames_used,
            "kb_in_sha": kb_in_sha, "kb_out_sha": agent.kb.sha256() if learn else kb_in_sha,
            "metrics": meter.metrics(), "steps": agent.n_steps, "outcome_counts": agent.outcome_counts,
            "areas": agent.areas, "tile_px": agent.kb.tile_px(env.console),
            "start": {"source_manifest_sha256": manifest_sha256(source), "source_rom_sha256": source["rom_sha256"],
                      "source_backend": source.get("backend"), "source_seed": source.get("seed"),
                      "source_agent_version": source.get("agent_version"), "source_log_len": len(source["log"]),
                      "t1": t1_info, "frames": start.frames, "entries_applied": start.entries,
                      "exact_cut": start.frames == cut, "frame_hash": start.frame_hash,
                      "source_checkpoint_matches": start_verified, "from_cache": from_cache},
            "t2_log_len": len(t2_log), "t2_log": t2_log, "manifest": manifest,
            "wall_seconds": round(time.time() - t0, 2), "kb": agent.shared_kb,
        }
        return result
    finally:
        env.close()
