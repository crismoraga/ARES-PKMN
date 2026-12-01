"""Tasks that run the pixel agent against an emulator and score it with the referee.

``AgentView`` is the only handle the agent gets: ``observe``, ``press``, ``wait``, ``frames``, ``buttons`` and,
on consoles with a touch screen (NDS: part of the console's interface, like the pad), ``can_touch`` and ``touch``.
It has no RAM, no referee, no savestate access. The referee (RAM reader) lives here, on the scoring side of the
wall, and its output is never passed to the agent.

T1 ("leave the intro"): from ``power_on`` with an empty or given KB, the agent must reach the overworld and move.

The literal rule "the first valid, not-in-battle snapshot whose ``(map_id, x, y)`` differs from the first valid one" is
tracked as ``naive_frames`` but is *not* the success criterion: on every game the referee reads valid zeros
(map 0, x 0, y 0) during boot, so it fires as soon as the game initialises, without a single step. Success is
``CONFIRM_STEPS`` walking steps seen by the referee: two consecutive valid, not-in-battle polls on the same map whose
position differs by one or two tiles. The referee is polled after every agent step (a RAM read costs well under a
millisecond; every step lasts about 30 frames) and never earlier than ``POLL_EVERY`` frames apart.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ares_u.pixel.agent import AGENT_VERSION, PixelAgent
from ares_u.pixel.env import BUTTONS, PixelEnv, referee_handle
from ares_u.pixel.kb import KnowledgeBase
from ares_u.pixel.record import manifest_from_env
from ares_u.pixel.referee import RefereeSnapshot, referee_for

POLL_EVERY = 120  # upper bound on the frames between two polls (the loop polls after every step as well)
CONFIRM_STEPS = 2


class AgentView:
    """Screen in, buttons out: the whole surface the agent can reach (no referee, no state load).

    ``can_touch`` is True only on consoles with a touch screen (NDS); only then the view is a ``_TouchView`` that has
    ``touch(x, y, hold, release)`` (bottom-screen pixel coordinates). Elsewhere there is no ``touch`` attribute."""

    __slots__ = ("_observe", "_press", "_wait", "_frames", "buttons")
    can_touch: bool = False

    def __new__(cls, env: PixelEnv) -> AgentView:
        if cls is AgentView and getattr(env, "console", "") == "nds":
            cls = _TouchView
        return object.__new__(cls)

    def __init__(self, env: PixelEnv) -> None:
        self._observe: Callable[[], NDArray[np.uint8]] = env.observe
        self._press: Callable[..., None] = env.press
        self._wait: Callable[[int], None] = env.wait
        self._frames: Callable[[], int] = lambda: env.frame_count
        self.buttons: tuple[str, ...] = tuple(BUTTONS)

    @property
    def frames(self) -> int:
        return self._frames()

    def observe(self) -> NDArray[np.uint8]:
        return self._observe()

    def press(self, buttons: frozenset[str], hold: int = 8, release: int = 8) -> None:
        self._press(buttons, hold, release)

    def wait(self, frames: int) -> None:
        self._wait(frames)


class _TouchView(AgentView):
    """``AgentView`` of a console with a touch screen."""

    __slots__ = ("_touch",)
    can_touch = True

    def __init__(self, env: PixelEnv) -> None:
        super().__init__(env)
        self._touch: Callable[..., None] = env.touch

    def touch(self, x: int, y: int, hold: int = 8, release: int = 8) -> None:
        self._touch(x, y, hold, release)


Pos = tuple[tuple[int, ...], int, int]


def _pos(snap: RefereeSnapshot) -> Pos:
    return (tuple(snap.map_id), int(snap.x), int(snap.y))


def run_t1(game: str, kb: KnowledgeBase, seed: int, max_frames: int, learn: bool = True,
           nds_backend: str | None = None, kb_out: str | Path | None = None, transfer: str = "bounded") -> dict[str, Any]:
    """Run T1 from ``power_on``. Returns the result dict; ``result["kb"]`` is the (updated when ``learn``) KB
    object (drop it before JSON-dumping the result)."""
    t0 = time.time()
    kb_in_sha = kb.sha256()
    env = PixelEnv(game, nds_backend=nds_backend, seed=seed)
    try:
        agent = PixelAgent(kb, env.console, seed, learn=learn, transfer=transfer)
        view = AgentView(env)
        referee = referee_for(game)
        first: Pos | None = None
        prev: Pos | None = None
        success_at: int | None = None
        success_pos: Pos | None = None
        naive_at: int | None = None
        first_step_at: int | None = None
        n_steps_seen = 0
        last_poll = -POLL_EVERY
        polls = valid_polls = 0
        trace: list[list[Any]] = []

        def poll() -> None:
            nonlocal first, prev, success_at, success_pos, naive_at, first_step_at, n_steps_seen, last_poll
            nonlocal polls, valid_polls
            last_poll = env.frame_count
            polls += 1
            try:
                snap = referee.snapshot(referee_handle(env))
            except Exception:  # an unreadable RAM is an invalid reading, not a crash of the run
                prev = None
                return
            if not snap.valid or snap.in_battle:
                prev = None
                return
            valid_polls += 1
            here = _pos(snap)
            entry: list[Any] = [env.frame_count, list(here[0]), here[1], here[2]]
            if len(trace) < 300 and (not trace or trace[-1][1:] != entry[1:]):
                trace.append(entry)
            if first is None:
                first = here
            elif here != first and naive_at is None:
                naive_at = env.frame_count
            if prev is not None and prev[0] == here[0] and 1 <= abs(here[1] - prev[1]) + abs(here[2] - prev[2]) <= 2:
                n_steps_seen += 1
                if first_step_at is None:
                    first_step_at = env.frame_count
                if n_steps_seen >= CONFIRM_STEPS and success_at is None:
                    success_at, success_pos = env.frame_count, here
            prev = here

        poll()
        while env.frame_count < max_frames and success_at is None:
            agent.step(view)
            poll()
        if success_at is None:
            poll()
        if learn:
            agent.kb.credit(game, env.frame_count, kb_in_sha)
        if kb_out is not None:
            agent.kb.save(kb_out)
        manifest = manifest_from_env(env, AGENT_VERSION)
        fp, sp = first, success_pos
        result: dict[str, Any] = {
            "game": game, "seed": seed, "platform": env.console, "learn": learn, "agent_version": AGENT_VERSION, "transfer": transfer,
            "success": success_at is not None, "frames_to_success": success_at, "frames_used": env.frame_count,
            "kb_in_sha": kb_in_sha, "kb_out_sha": agent.kb.sha256() if learn else kb_in_sha,
            "outcome_counts": agent.outcome_counts, "button_log_len": len(agent.records), "steps": agent.n_steps,
            "button_log": [[r.frames, r.context, r.button, r.outcome, r.reward] for r in agent.records],
            "first_pos": None if fp is None else [list(fp[0]), fp[1], fp[2]],
            "success_pos": None if sp is None else [list(sp[0]), sp[1], sp[2]],
            "same_map": bool(fp is not None and sp is not None and fp[0] == sp[0]),
            "naive_frames": naive_at, "frames_to_first_step": first_step_at, "steps_seen": n_steps_seen,
            "polls": polls, "valid_polls": valid_polls, "pos_trace": trace, "areas": agent.areas,
            "tile_px": agent.kb.tile_px(env.console), "wall_seconds": round(time.time() - t0, 2),
            "manifest": manifest, "kb": agent.shared_kb,
        }
        return result
    finally:
        env.close()
