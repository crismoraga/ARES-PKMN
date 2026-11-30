"""Game-agnostic pixel agent: sees RGB frames only, presses pad buttons only, learns a transferable KB.

The agent never touches RAM, savestates, referees or recorders: it talks to an *AgentView* (``observe``,
``press``, ``wait``, ``frames``, ``buttons``; implemented by ``ares_u.pixel.tasks.AgentView``) and to the
vision primitives of :mod:`ares_u.pixel.vision`. Nothing in this file refers to a particular game: the only
knowledge it starts with is the pad (button names) and the vision thresholds that are fractions of the frame.

One decision per :meth:`PixelAgent.step`:

1. *Context* of the current frame (coarse, the transferable key of the KB): ``blank`` (flat or fading),
   ``battle`` (>= 2 HP bars; ``battle_menu`` with a cursor), ``menu`` (cursor marks), ``text`` (message box),
   otherwise ``field``. A ``field`` frame is only called ``field`` while the agent has recently seen the
   background scroll (it is walking on a map); a field-looking frame without recent scrolling (title and
   intro screens, cutscenes) is ``scene``, so that "directions do nothing" learned on a title screen does not
   poison the overworld.
2. *Choice*: per-context UCB over what the KB knows (outcome counts + a novelty value), an epsilon that grows
   when nothing new has been seen for a while, buttons whose dominant outcome in that context is "nothing"
   are dropped once tried enough, and in ``field`` a dead-reckoned least-visited-neighbour explorer.
3. *Press, settle, label*: the consequence of the press is labelled (``moved``, ``blocked``,
   ``text_advanced``, ``menu_opened``, ``menu_closed``, ``cursor_moved``, ``screen_changed``,
   ``minor_change``, ``nothing``) and written to the KB together with a novelty reward.

Everything is deterministic given (seed, KB, start state).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from ares_u.pixel import vision as V
from ares_u.pixel.kb import KnowledgeBase

AGENT_VERSION = "pixel-agent-0.1"

DIRS: tuple[str, ...] = ("UP", "DOWN", "LEFT", "RIGHT")
DELTA: dict[str, tuple[int, int]] = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
CORE: tuple[str, ...] = ("A", "B", "START") + DIRS
WAIT = "WAIT"
OUTCOMES: tuple[str, ...] = ("moved", "blocked", "text_advanced", "menu_opened", "menu_closed", "cursor_moved",
                             "screen_changed", "minor_change", "nothing")

HOLD = 8
RELEASE_DIR = 8
RELEASE_OTHER = 12
WAIT_FRAMES = 30
SETTLE_STEP = 4  # frames between the two observations compared while settling
SETTLE_CAP = 60  # frames after the release
SETTLE_CAP_TEXT = 120  # same with a message box on screen (text is printed character by character)
SETTLE_NEED = 2  # consecutive equal pairs that end the wait
SETTLE_TOL = 0.004  # fraction of pixels allowed to differ between two "equal" observations (animated tiles)
SETTLE_PX_TEXT = 2  # changed pixels allowed with a message box on screen (a printed character is ~20 px; the
#                     blinking "more" arrow is excluded by its corner)
PIX_DIFF = 24  # per-channel difference that counts as a changed pixel

NOVEL_DIST = 0.12  # signature distance above which a frame is new for this episode
SCREEN_DIST = 0.45  # signature distance above which the whole screen changed
MINOR_DIST = 0.02
MODE_THR = 0.5
MODE_CAP = 48

MOBILE_WINDOW = 16  # field/scene steps during which a scroll keeps the context "field"
DEAD_MIN_N = 4  # trials before a button can be dropped as useless in a context
DEAD_SHARE = 0.8
UCB_C = 0.5
EPS_BASE = 0.04
BLOCK_AFTER = 2  # failed presses before an edge counts as blocked
MENU_RUN_EXIT = 14  # consecutive menu steps after which the learned "close" button is preferred


class View(Protocol):
    """What the agent may use (see ``ares_u.pixel.tasks.AgentView``)."""

    @property
    def frames(self) -> int: ...

    @property
    def buttons(self) -> tuple[str, ...]: ...

    def observe(self) -> NDArray[np.uint8]: ...

    def press(self, buttons: frozenset[str], hold: int = 8, release: int = 8) -> None: ...

    def wait(self, frames: int) -> None: ...


@dataclass
class Percept:
    raw: str  # blank / battle / battle_menu / menu / text / field
    sig: NDArray[np.float32]
    marks: tuple[tuple[int, int], ...]
    has_text: bool


@dataclass(frozen=True)
class StepRecord:
    frames: int  # frame counter before the press
    context: str
    button: str
    outcome: str
    reward: float
    spent: int  # frames the whole step took


def isolated_bars(bars: list[V.HPBar]) -> list[V.HPBar]:
    """HP gauges are thin strips separated from each other; striped floors and panels produce stacks of touching
    "bars" with the same left edge, which are dropped (a bar touching another one vertically is not a gauge)."""
    keep: list[V.HPBar] = []
    for i, a in enumerate(bars):
        touching = False
        for j, b in enumerate(bars):
            if i == j:
                continue
            gap = max(a.box.y0 - b.box.y1, b.box.y0 - a.box.y1)
            overlap = min(a.box.x1, b.box.x1) - max(a.box.x0, b.box.x0)
            if gap <= 2 and overlap >= 0.5 * min(a.box.width, b.box.width):
                touching = True
                break
        if not touching:
            keep.append(a)
    return keep


def perceive(frame: NDArray[np.uint8]) -> Percept:
    """Raw coarse context of one frame plus its signature."""
    sig = V.frame_signature(frame)
    if float(V.luma(V.main_screen(frame)).std()) < V.BLANK_STD:
        return Percept("blank", sig, (), False)
    bars = isolated_bars(V.hp_bars(frame))
    marks = tuple(sorted(V.cursor_marks(frame)))
    has_text = V.text_box(frame) is not None
    if len(bars) >= 2:
        return Percept("battle_menu" if marks else "battle", sig, marks, has_text)
    if marks:
        return Percept("menu", sig, marks, has_text)
    if has_text:
        return Percept("text", sig, marks, has_text)
    return Percept("field", sig, marks, has_text)


def _is_menu(raw: str) -> bool:
    return raw in ("menu", "battle_menu")


def _changed_fraction(a: NDArray[np.uint8], b: NDArray[np.uint8]) -> float:
    if a.shape != b.shape:
        return 1.0
    return float((np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2) > PIX_DIFF).mean())


class _SigStore:
    """Signatures seen this episode (growable matrix) for the novelty reward."""

    def __init__(self) -> None:
        self._mat: NDArray[np.float32] | None = None
        self._n = 0

    def novel(self, sig: NDArray[np.float32], thr: float) -> bool:
        if self._mat is None or self._n == 0 or self._mat.shape[1] != sig.shape[0]:
            return True
        dist = np.linalg.norm(self._mat[:self._n] - sig[None, :], axis=1)
        return bool(float(dist.min()) > thr)

    def add(self, sig: NDArray[np.float32]) -> None:
        if self._mat is None or self._mat.shape[1] != sig.shape[0]:
            self._mat = np.zeros((256, sig.shape[0]), dtype=np.float32)
            self._n = 0
        if self._n >= self._mat.shape[0]:
            self._mat = np.concatenate([self._mat, np.zeros_like(self._mat)], axis=0)
        self._mat[self._n] = sig
        self._n += 1


class PixelAgent:
    """See the module docstring. ``learn=False`` freezes ``kb`` (a private clone adapts within the run)."""

    def __init__(self, kb: KnowledgeBase, platform: str, seed: int, learn: bool = True) -> None:
        self.learn = learn
        self.shared_kb = kb
        self.kb: KnowledgeBase = kb if learn else KnowledgeBase.from_json(kb.to_json())
        self.platform = platform
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.n_steps = 0
        self.records: list[StepRecord] = []
        self.outcome_counts: dict[str, dict[str, int]] = {}
        self._frame: NDArray[np.uint8] | None = None
        self._percept: Percept | None = None
        self._settled = True
        self._greedy_next = False
        self._sigs = _SigStore()
        self._since_novel = 0
        self._field_steps = 0
        self._last_move_fs = -10 ** 9
        self._menu_run = 0
        self._tile: int | None = self.kb.tile_px(platform)
        # per-area dead reckoning
        self._pos = (0, 0)
        self._visits: dict[tuple[int, int], int] = {(0, 0): 1}
        self._blocked: dict[tuple[tuple[int, int], str], int] = {}
        self._last_dir: str | None = None
        self._last_blocked = False
        self.areas = 0

    # ------------------------------------------------------------------ public
    def step(self, view: View) -> StepRecord:
        """Observe, pick a button, press it, settle, label the consequence, learn."""
        if self._frame is None or self._percept is None:
            self._frame = view.observe()
            self._percept = perceive(self._frame)
            self._sigs.add(self._percept.sig)
            self._note_mode(self._percept.sig)
        f0, p0 = self._frame, self._percept
        ctx = self._context(p0)
        button = self._choose(ctx, view.buttons)
        start = view.frames
        if button == WAIT:
            view.wait(WAIT_FRAMES)
        else:
            view.press(frozenset({button}), HOLD, RELEASE_DIR if button in DIRS else RELEASE_OTHER)
        f1, settled = self._settle(view, f0)
        p1 = perceive(f1)
        outcome = self._label(ctx, button, p0, p1, f0, f1)
        reward = 1.0 if self._sigs.novel(p1.sig, NOVEL_DIST) else 0.0
        self._sigs.add(p1.sig)
        self._since_novel = 0 if reward > 0 else self._since_novel + 1
        self._menu_run = self._menu_run + 1 if _is_menu(p1.raw) else 0
        if ctx in ("field", "scene"):
            self._field_steps += 1
        ambiguous = outcome == "text_advanced" and not self._settled  # the text may have moved by itself
        self._learn(ctx, button, outcome, reward, p1, record_button=not ambiguous)
        self._frame, self._percept, self._settled = f1, p1, settled
        self.n_steps += 1
        rec = StepRecord(start, ctx, button, outcome, reward, view.frames - start)
        self.records.append(rec)
        self.outcome_counts.setdefault(ctx, {})
        self.outcome_counts[ctx][outcome] = self.outcome_counts[ctx].get(outcome, 0) + 1
        return rec

    # ------------------------------------------------------------------ context
    def _context(self, p: Percept) -> str:
        if p.raw != "field":
            return p.raw
        return "field" if self._field_steps - self._last_move_fs <= MOBILE_WINDOW else "scene"

    # ------------------------------------------------------------------ settling
    @staticmethod
    def _same(a: NDArray[np.uint8], b: NDArray[np.uint8], box: V.Box | None) -> bool:
        """Equal up to the blinking "more" arrow (corner of the message box) and a few animated pixels. Inside a
        message box only ``SETTLE_PX_TEXT`` changed pixels are tolerated (a printed character must count);
        outside it the usual fraction of the frame."""
        if a.shape != b.shape:
            return False
        diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2) > PIX_DIFF
        if box is None:
            return float(diff.mean()) <= SETTLE_TOL
        x0, y0, x1, y1 = box.as_tuple()
        bh, bw = y1 - y0, x1 - x0
        inside = diff[y0:y1, x0:x1].copy()
        inside[int(bh * 0.6):, int(bw * 0.8):] = False
        diff[y0:y1, x0:x1] = False
        return int(inside.sum()) <= SETTLE_PX_TEXT and float(diff.mean()) <= SETTLE_TOL

    def _settle(self, view: View, f0: NDArray[np.uint8]) -> tuple[NDArray[np.uint8], bool]:
        """Wait until ``SETTLE_NEED`` consecutive pairs of observations ``SETTLE_STEP`` frames apart agree (or the cap).
        When nothing visible has happened yet the wait is extended once: fades and delayed effects start late.
        Returns the last frame and whether it is settled."""
        prev = view.observe()
        box = V.text_box(prev)
        cap = SETTLE_CAP_TEXT if box is not None else SETTLE_CAP
        waited, eq, need = 0, 0, SETTLE_NEED
        while waited < cap:
            view.wait(SETTLE_STEP)
            waited += SETTLE_STEP
            cur = view.observe()
            eq = eq + 1 if self._same(prev, cur, box) else 0
            prev = cur
            if eq >= need:
                if need == SETTLE_NEED and self._same(prev, f0, box):
                    need = 5
                    cap = max(cap, waited + 4 * need)
                    continue
                return prev, True
        return prev, False

    # ------------------------------------------------------------------ labelling
    def _label(self, ctx: str, button: str, p0: Percept, p1: Percept, f0: NDArray[np.uint8],
               f1: NDArray[np.uint8]) -> str:
        is_dir = button in DIRS
        dist = float(np.linalg.norm(p0.sig - p1.sig)) if p0.sig.shape == p1.sig.shape else 2.0
        if is_dir and ctx in ("field", "scene"):
            motion = V.estimate_motion(f0, f1)
            if motion.kind == "scroll":
                self._on_scroll(motion.dx, motion.dy, f1)
                self._last_move_fs = self._field_steps + 1
                return "moved"
            if motion.kind == "transition":
                self._reset_area()
                return "screen_changed"
        m0, m1 = _is_menu(p0.raw), _is_menu(p1.raw)
        if m1 and not m0:
            return "menu_opened"
        if m0 and not m1:
            return "menu_closed"
        if m0 and m1 and p0.marks != p1.marks:
            return "cursor_moved"
        if (p0.has_text or p1.has_text) and V.text_box_changed(f0, f1):
            return "text_advanced"
        if (p0.raw == "blank") != (p1.raw == "blank") or dist > SCREEN_DIST:
            if p1.raw == "field":
                self._reset_area()
            return "screen_changed"
        if is_dir and ctx == "field":
            return "blocked"
        if dist >= MINOR_DIST or _changed_fraction(f0, f1) > 0.003:
            return "minor_change"
        return "nothing"

    # ------------------------------------------------------------------ dead reckoning
    def _tile_px(self, frame: NDArray[np.uint8]) -> int:
        return self._tile if self._tile else V.step_px(frame)

    def _on_scroll(self, dx: int, dy: int, frame: NDArray[np.uint8]) -> None:
        mx, my = -dx, -dy  # the player's displacement is the opposite of the background's
        mag = max(abs(mx), abs(my))
        if 6 <= mag <= 40:
            self.kb.record_step(self.platform, mag)
            self._tile = self.kb.tile_px(self.platform)
        tiles = max(1, int(round(mag / max(1, self._tile_px(frame)))))
        if abs(mx) >= abs(my):
            step = (int(math.copysign(tiles, mx)), 0)
            self._last_dir = "RIGHT" if mx > 0 else "LEFT"
        else:
            step = (0, int(math.copysign(tiles, my)))
            self._last_dir = "DOWN" if my > 0 else "UP"
        self._pos = (self._pos[0] + step[0], self._pos[1] + step[1])
        self._visits[self._pos] = self._visits.get(self._pos, 0) + 1

    def _reset_area(self) -> None:
        self._pos = (0, 0)
        self._visits = {(0, 0): 1}
        self._blocked = {}
        self._last_dir = None
        self.areas += 1

    # ------------------------------------------------------------------ learning
    def _note_mode(self, sig: NDArray[np.float32]) -> None:
        vec = [float(x) for x in sig]
        pid, _ = self.kb.modes.classify(vec, MODE_THR)
        if pid is None and len(self.kb.modes.entries) >= MODE_CAP:
            return
        self.kb.modes.observe(vec, MODE_THR)

    def _learn(self, ctx: str, button: str, outcome: str, reward: float, p1: Percept,
               record_button: bool = True) -> None:
        if button in DIRS and ctx in ("field", "scene"):
            edge = (self._pos, button)
            if outcome == "blocked":
                self._blocked[edge] = self._blocked.get(edge, 0) + 1
        self._last_blocked = outcome == "blocked"
        self._note_mode(p1.sig)
        # kb.buttons / kb.values are always written: with learn=False they are the private clone
        if record_button:
            self.kb.record_button(ctx, button, outcome)
        self.kb.record_value(ctx, button, reward)

    # ------------------------------------------------------------------ selection
    def _n_tried(self, ctx: str, button: str) -> int:
        cnt = self.kb.buttons.get(ctx, {}).get(button)
        return 0 if cnt is None else int(cnt.total)

    def _is_dead(self, ctx: str, button: str) -> bool:
        cnt = self.kb.buttons.get(ctx, {}).get(button)
        if cnt is None or cnt.total < DEAD_MIN_N:
            return False
        return cnt.c.get("nothing", 0.0) / cnt.total >= DEAD_SHARE

    def _ucb_pick(self, ctx: str, actions: list[str], goal: tuple[str, ...] = ()) -> str:
        """UCB over (context, button): unseen buttons first (random order), then the learned goal probability
        (``goal`` outcomes) or the novelty value, plus an exploration bonus; useless buttons are dropped."""
        live = [a for a in actions if not self._is_dead(ctx, a)] or actions
        total = sum(self._n_tried(ctx, a) for a in live) + 1
        scores: list[float] = []
        for a in live:
            n = self._n_tried(ctx, a)
            if n == 0:
                scores.append(math.inf)
                continue
            if goal:
                cnt = self.kb.buttons[ctx][a]
                base = sum(cnt.c.get(o, 0.0) for o in goal) / cnt.total
            else:
                st = self.kb.values.get(ctx, {}).get(a)
                base = 0.0 if st is None else st.mean
            scores.append(base + UCB_C * math.sqrt(math.log(total) / n))
        best = max(scores)
        tied = [a for a, s in zip(live, scores) if s >= best - 1e-9]
        return tied[int(self.rng.integers(len(tied)))]

    def _epsilon(self) -> float:
        return EPS_BASE + min(0.5, 0.01 * max(0, self._since_novel - 20))

    def _choose(self, ctx: str, allowed: tuple[str, ...]) -> str:
        core = [b for b in CORE if b in allowed]
        if not core:
            return WAIT
        if self._greedy_next:
            self._greedy_next = False
        elif float(self.rng.random()) < self._epsilon():
            self._greedy_next = True  # after a random perturbation take the learned best action (e.g. START, then A)
            pool = list(allowed) + ([WAIT] if ctx in ("blank", "scene", "battle") else [])
            return pool[int(self.rng.integers(len(pool)))]
        if ctx == "field":
            return self._choose_field(core)
        if ctx == "text":
            return self._ucb_pick(ctx, core, goal=("text_advanced",))
        if ctx in ("menu", "battle_menu") and self._menu_run >= MENU_RUN_EXIT:
            closer = self.kb.button_for(ctx, "menu_closed", core, min_n=1)
            if closer is not None and float(self.rng.random()) < 0.5:
                return closer
        actions = core + ([WAIT] if ctx in ("blank", "scene", "battle") else [])
        return self._ucb_pick(ctx, actions)

    def _choose_field(self, core: list[str]) -> str:
        dirs = [d for d in DIRS if d in core]
        others = [b for b in core if b not in DIRS]
        poke = 0.45 if self._last_blocked else 0.03
        if others and (not dirs or float(self.rng.random()) < poke):
            return self._ucb_pick("field", others, goal=("text_advanced", "menu_opened"))
        best_s = math.inf
        pick = dirs[0]
        for d in dirs:
            dx, dy = DELTA[d]
            nxt = (self._pos[0] + dx, self._pos[1] + dy)
            blocked = self._blocked.get((self._pos, d), 0) >= BLOCK_AFTER
            s = float(self._visits.get(nxt, 0)) + (6.0 if blocked else 0.0)
            s += -0.4 if (d == self._last_dir and not blocked) else 0.0
            s += 0.25 * float(self.rng.random())
            if s < best_s:
                best_s, pick = s, d
        return pick
