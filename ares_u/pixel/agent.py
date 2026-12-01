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

On consoles whose interface includes a touch screen (the view says ``can_touch``) the agent also has *touch
arms*: one per cell of a coarse 3x3 partition of the touch screen, named ``touch:r{row}c{col}``. The point tapped
for a cell is the centre of a tappable-looking target (framed boxes from ``vision.find_boxes`` and compact regions
outlined by strong colour edges: buttons, keys; the largest ``TOUCH_BOXES``) whose centre falls in the cell (a
second target in a cell gets a ``.1`` suffix); only the targets are offered, or all nine cells (tapped at the cell
centre) when the touch screen shows none. The names are location keys, not coordinates, so what is learned about them is
transferable between games. They are labelled and recorded exactly like buttons and compete with them under the
same UCB / epsilon logic; pooled into one entry of the bandit (the touch screen is one more way to act, its many
cells must not drown the pad) and, when that entry wins, the cell is chosen among the arms by the same rule.

Everything is deterministic given (seed, KB, start state).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from ares_u.pixel import vision as V
from ares_u.pixel.kb import Counts, KnowledgeBase, Stat

AGENT_VERSION = "pixel-agent-0.5"  # 0.4: optional HP-gauge battle reward; 0.5: optional damage-only reward in battle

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
TOUCH_PREFIX = "touch:"
TOUCH_GRID = 3  # touch arms are the cells of a TOUCH_GRID x TOUCH_GRID partition of the touch screen
TOUCH_BOXES = 6  # tap targets (largest first) offered at a time
TOUCH_PATIENCE = 12  # steps without a new screen after which the touch screen is tried (buttons come first)
TOUCH_EDGE = 40  # colour step between neighbouring pixels that outlines a button
TOUCH_BLOB_MIN = 0.003  # bounds of a button-sized region, as fractions of the touch screen area
TOUCH_BLOB_MAX = 0.12
MENU_RUN_EXIT = 14  # consecutive menu steps after which the learned "close" button is preferred
UNTRIED = 1e6  # score floor of an action with imported knowledge but no trial in this episode
PRIOR_N_SAME = 6.0  # max pseudo-trials an imported (context, action) brings when learned on the same console family
PRIOR_N_CROSS = 2.0  # same, learned on another console family (or of unknown family)
FAMILY_SEP = "|"  # KB context keys written by this agent are "<console family>|<context>"


def _family_key(platform: str, ctx: str) -> str:
    return f"{platform}{FAMILY_SEP}{ctx}"


def _scaled_counts(cnt: Counts, cap: float) -> Counts:
    total = cnt.total
    f = 1.0 if total <= cap or total <= 0 or math.isinf(cap) else cap / total
    return Counts({k: v * f for k, v in cnt.c.items()})


def _scaled_stat(st: Stat, cap: float) -> Stat:
    if math.isinf(cap):
        return Stat(st.n, st.mean, st.m2)
    n = min(st.n, max(1, int(round(cap))))
    return Stat(n, st.mean, st.m2 * (n / st.n) if st.n else 0.0)


@dataclass(frozen=True)
class TransferPolicy:
    """How imported knowledge enters an episode: the pseudo-trial cap per (context, action) for knowledge learned on
    the same console family and on others (``math.inf`` = full weight, 0 = ignored), and whether the exploration
    term counts only this episode's trials (so every action is still tried once in the new game)."""

    prior_same: float = PRIOR_N_SAME
    prior_cross: float = PRIOR_N_CROSS
    live_explore: bool = True


TRANSFER_POLICIES: dict[str, TransferPolicy] = {
    "naive": TransferPolicy(math.inf, math.inf, False),  # everything at full weight (agent 0.1 behaviour)
    "family": TransferPolicy(math.inf, 0.0, False),  # only same-console-family knowledge, full weight
    "bounded": TransferPolicy(PRIOR_N_SAME, PRIOR_N_CROSS, True),
    "family_bounded": TransferPolicy(PRIOR_N_SAME, 0.0, True),
}


def tempered_prior(kb: KnowledgeBase, platform: str, policy: TransferPolicy = TransferPolicy()) -> KnowledgeBase:
    """The working KB an episode starts from: what ``kb`` knows, as a *bounded* prior.

    Every imported (context, action) entry is shrunk to at most ``PRIOR_N_SAME`` pseudo-trials when it was learned
    on this console family and ``PRIOR_N_CROSS`` otherwise (both tiers add up), so evidence from the game being
    played overrides imported beliefs after a few presses instead of being drowned by thousands of trials from
    other games (the failure of naive transfer). Locomotion is already keyed by console family and is copied
    as is; screen-mode prototypes are per game and are not imported."""
    work = KnowledgeBase.empty()
    work.locomotion = {p: Counts(dict(c.c)) for p, c in kb.locomotion.items()}
    for key, per in kb.buttons.items():
        fam, sep, ctx = key.rpartition(FAMILY_SEP)
        cap = policy.prior_same if sep and fam == platform else policy.prior_cross
        if cap <= 0:
            continue
        ctx = ctx if sep else key
        for a, cnt in per.items():
            dst = work.buttons.setdefault(ctx, {}).setdefault(a, Counts())
            dst.c = dst.merge(_scaled_counts(cnt, cap)).c
    for key, acts in kb.values.items():
        fam, sep, ctx = key.rpartition(FAMILY_SEP)
        cap = policy.prior_same if sep and fam == platform else policy.prior_cross
        if cap <= 0:
            continue
        ctx = ctx if sep else key
        for a, st in acts.items():
            work.values.setdefault(ctx, {})[a] = work.values.get(ctx, {}).get(a, Stat()).merge(_scaled_stat(st, cap))
    return work


class View(Protocol):
    """What the agent may use (see ``ares_u.pixel.tasks.AgentView``)."""

    @property
    def frames(self) -> int: ...

    @property
    def buttons(self) -> tuple[str, ...]: ...

    def observe(self) -> NDArray[np.uint8]: ...

    def press(self, buttons: frozenset[str], hold: int = 8, release: int = 8) -> None: ...

    def wait(self, frames: int) -> None: ...

    # touch-capable views also provide ``can_touch: bool = True`` and
    # ``touch(x, y, hold=8, release=8)`` (bottom-screen pixel coordinates); the agent probes them with getattr.


@dataclass
class Percept:
    raw: str  # blank / battle / battle_menu / menu / text / field
    sig: NDArray[np.float32]
    marks: tuple[tuple[int, int], ...]
    has_text: bool
    bars: tuple[float, ...] = ()  # HP gauge fills from top to bottom (battle screens only)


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
        fills = tuple(float(b.fill) for b in sorted(bars, key=lambda b: b.box.as_tuple()[1]))
        return Percept("battle_menu" if marks else "battle", sig, marks, has_text, fills)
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


def _touch_cell(x: float, y: float, w: int, h: int) -> tuple[int, int]:
    return (min(TOUCH_GRID - 1, max(0, int(y * TOUCH_GRID / h))), min(TOUCH_GRID - 1, max(0, int(x * TOUCH_GRID / w))))


def _touch_blobs(rgb: NDArray[np.uint8]) -> list[tuple[int, int, int, int]]:
    """Compact, button-sized regions of one screen: connected areas enclosed by strong colour edges (a button, a
    key, an icon, a labelled field), as ``(x0, y0, x1, y1)``. Edges are steps above ``TOUCH_EDGE`` between
    neighbouring pixels, so faint watermarks and gradients do not count."""
    h, w = rgb.shape[:2]
    pix = rgb.astype(np.int16)
    edge = np.zeros((h, w), dtype=bool)
    dx = np.abs(np.diff(pix, axis=1)).max(axis=2) > TOUCH_EDGE
    edge[:, 1:] |= dx
    edge[:, :-1] |= dx
    dy = np.abs(np.diff(pix, axis=0)).max(axis=2) > TOUCH_EDGE
    edge[1:] |= dy
    edge[:-1] |= dy
    mask = ndimage.binary_fill_holes(ndimage.binary_closing(edge, structure=np.ones((3, 3)), iterations=2))
    labels, _ = ndimage.label(mask)
    out: list[tuple[int, int, int, int]] = []
    for sl in ndimage.find_objects(labels):
        ys, xs = sl
        bw, bh = xs.stop - xs.start, ys.stop - ys.start
        if TOUCH_BLOB_MIN * h * w <= bw * bh <= TOUCH_BLOB_MAX * h * w and max(bw, bh) <= 8 * min(bw, bh):
            out.append((xs.start, ys.start, xs.stop, ys.stop))
    return out


def touch_arms(frame: NDArray[np.uint8]) -> dict[str, tuple[int, int]]:
    """``{arm name: (x, y)}`` for the touch screen of ``frame`` (the bottom screen of a stacked frame, else the
    whole frame). Anything that looks tappable is a target: framed boxes (``vision.find_boxes``) and compact
    regions bounded by strong colour edges (buttons, keys). The ``TOUCH_BOXES`` largest are arms, tapped at their
    centre and named after the cell of the 3x3 partition that holds the centre (a second target in the same cell
    gets ``.1``, a third ``.2``, largest first). With no target in sight the arms are the nine cells, tapped at
    the cell centre."""
    y_off, rgb = V.screens(frame)[-1]
    h, w = rgb.shape[:2]
    targets = [(b.area, b.x0, b.y0 - y_off, b.x1, b.y1 - y_off) for b in V.find_boxes(frame, max_boxes=24)
               if b.center[1] >= y_off]
    for x0, y0, x1, y1 in _touch_blobs(rgb):
        targets.append(((x1 - x0) * (y1 - y0), x0, y0, x1, y1))
    targets.sort(key=lambda t: (-t[0], t[2], t[1]))
    pts: list[tuple[int, int]] = []
    for _, x0, y0, x1, y1 in targets:
        pt = (min(w - 1, max(0, (x0 + x1) // 2)), min(h - 1, max(0, (y0 + y1) // 2)))
        if all(abs(pt[0] - q[0]) + abs(pt[1] - q[1]) > 6 for q in pts):
            pts.append(pt)
        if len(pts) >= TOUCH_BOXES:
            break
    out: dict[str, tuple[int, int]] = {}
    if pts:
        used: dict[tuple[int, int], int] = {}
        for x, y in pts:
            cell = _touch_cell(x, y, w, h)
            k = used.get(cell, 0)
            used[cell] = k + 1
            out[f"{TOUCH_PREFIX}r{cell[0]}c{cell[1]}" + (f".{k}" if k else "")] = (x, y)
        return dict(sorted(out.items()))
    for r in range(TOUCH_GRID):
        for c in range(TOUCH_GRID):
            out[f"{TOUCH_PREFIX}r{r}c{c}"] = (int((c + 0.5) * w / TOUCH_GRID), int((r + 0.5) * h / TOUCH_GRID))
    return out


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

    def __init__(self, kb: KnowledgeBase, platform: str, seed: int, learn: bool = True,
                 transfer: str = "bounded", hp_reward: float = 0.0, battle_goal_only: bool = False) -> None:
        # hp_reward > 0: in battle, a drop of the TOP HP gauge (the opponent's in every generation) is rewarded and a
        # drop of the BOTTOM one (the player's) is penalised at half weight. Pixels only; 0 keeps 0.3 behaviour.
        self.hp_reward = hp_reward
        # battle_goal_only: inside a battle (two HP gauges on screen) the reward is the damage signal alone; visual
        # novelty (opening the bag, the party list...) is not rewarded there. Outside battles nothing changes.
        self.battle_goal_only = battle_goal_only
        self._foe_fill: float | None = None
        self._own_fill: float | None = None
        self._calm = 0
        self.transfer = transfer
        self.policy = TRANSFER_POLICIES[transfer]
        self.learn = learn
        self.shared_kb = kb
        self.prior = kb
        self.work: KnowledgeBase = tempered_prior(kb, platform, self.policy)  # decisions read and write this one
        self.live = KnowledgeBase.empty()  # this episode's evidence only, keyed by console family
        self._out: KnowledgeBase | None = None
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
        self._tile: int | None = self.work.tile_px(platform)
        # per-area dead reckoning
        self._pos = (0, 0)
        self._visits: dict[tuple[int, int], int] = {(0, 0): 1}
        self._blocked: dict[tuple[tuple[int, int], str], int] = {}
        self._last_dir: str | None = None
        self._last_blocked = False
        self.areas = 0
        self._arms: dict[str, tuple[int, int]] = {}

    # ------------------------------------------------------------------ public
    @property
    def kb(self) -> KnowledgeBase:
        """The KB this episode hands on: the input KB plus this episode's evidence (the input KB when frozen).
        The same object is returned until the agent learns something new, so ``credit`` then ``save`` work."""
        if not self.learn:
            return self.prior
        if self._out is None:
            self._out = self.prior.merge(self.live)
        return self._out

    def step(self, view: View) -> StepRecord:
        """Observe, pick a button, press it, settle, label the consequence, learn."""
        if self._frame is None or self._percept is None:
            self._frame = view.observe()
            self._percept = perceive(self._frame)
            self._sigs.add(self._percept.sig)
            self._note_mode(self._percept.sig)
        f0, p0 = self._frame, self._percept
        ctx = self._context(p0)
        touch: Any = getattr(view, "touch", None)
        stuck = self._since_novel >= TOUCH_PATIENCE
        self._arms = touch_arms(f0) if (stuck and bool(getattr(view, "can_touch", False)) and touch is not None) else {}
        button = self._choose(ctx, view.buttons)
        start = view.frames
        if button == WAIT:
            view.wait(WAIT_FRAMES)
        elif button in self._arms:
            x, y = self._arms[button]
            touch(x, y, HOLD, RELEASE_OTHER)
        else:
            view.press(frozenset({button}), HOLD, RELEASE_DIR if button in DIRS else RELEASE_OTHER)
        f1, settled = self._settle(view, f0)
        p1 = perceive(f1)
        outcome = self._label(ctx, button, p0, p1, f0, f1)
        reward = 1.0 if self._sigs.novel(p1.sig, NOVEL_DIST) else 0.0
        if self.hp_reward > 0.0:
            in_battle = len(p0.bars) >= 2 or len(p1.bars) >= 2
            hp = self._battle_reward(p1)
            reward = hp if (self.battle_goal_only and in_battle) else reward + hp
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

    def _battle_reward(self, p: Percept) -> float:
        """Damage seen on the HP gauges since the last battle frame (top = opponent, bottom = player)."""
        if len(p.bars) < 2:
            self._calm += 1
            if self._calm > 8:  # out of battle for a while: the next gauges belong to a new battle
                self._foe_fill = self._own_fill = None
            return 0.0
        self._calm = 0
        foe, own = p.bars[0], p.bars[-1]
        r = 0.0
        if self._foe_fill is not None and foe < self._foe_fill - 0.02:
            r += self.hp_reward * min(1.0, 3.0 * (self._foe_fill - foe))
        if self._own_fill is not None and own < self._own_fill - 0.02:
            r -= 0.5 * self.hp_reward * min(1.0, 3.0 * (self._own_fill - own))
        self._foe_fill, self._own_fill = foe, own
        return r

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
            self.work.record_step(self.platform, mag)
            self.live.record_step(self.platform, mag)
            self._out = None
            self._tile = self.work.tile_px(self.platform)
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
        pid, _ = self.live.modes.classify(vec, MODE_THR)
        if pid is None and len(self.live.modes.entries) >= MODE_CAP:
            return
        self.live.modes.observe(vec, MODE_THR)

    def _learn(self, ctx: str, button: str, outcome: str, reward: float, p1: Percept,
               record_button: bool = True) -> None:
        if button in DIRS and ctx in ("field", "scene"):
            edge = (self._pos, button)
            if outcome == "blocked":
                self._blocked[edge] = self._blocked.get(edge, 0) + 1
        self._last_blocked = outcome == "blocked"
        self._note_mode(p1.sig)
        # the working KB always learns (with learn=False the input KB is left untouched)
        fam = _family_key(self.platform, ctx)
        if record_button:
            self.work.record_button(ctx, button, outcome)
            self.live.record_button(fam, button, outcome)
        self.work.record_value(ctx, button, reward)
        self.live.record_value(fam, button, reward)
        self._out = None

    # ------------------------------------------------------------------ selection
    def _n_tried(self, ctx: str, button: str) -> int:
        cnt = self.work.buttons.get(ctx, {}).get(button)
        return 0 if cnt is None else int(cnt.total)

    def _n_live(self, ctx: str, group: list[str]) -> int:
        """Trials of these actions in *this* episode (the exploration term never counts imported pseudo-trials)."""
        if not self.policy.live_explore:
            return self._stat(ctx, group, ())[0]
        per = self.live.buttons.get(_family_key(self.platform, ctx), {})
        return sum(int(per[a].total) for a in group if a in per)

    def _score(self, ctx: str, group: list[str], goal: tuple[str, ...], total: int) -> float:
        """UCB score. An action never tried in this episode goes first (prior knowledge only orders those: the
        higher its imported value, the earlier); the bonus shrinks with this episode's trials only."""
        n_work, base = self._stat(ctx, group, goal)
        n = self._n_live(ctx, group)
        if n == 0:
            return math.inf if n_work == 0 else UNTRIED + base
        return base + UCB_C * math.sqrt(math.log(total) / n)

    def _is_dead(self, ctx: str, button: str) -> bool:
        cnt = self.work.buttons.get(ctx, {}).get(button)
        if cnt is None or cnt.total < DEAD_MIN_N:
            return False
        return cnt.c.get("nothing", 0.0) / cnt.total >= DEAD_SHARE

    def _stat(self, ctx: str, group: list[str], goal: tuple[str, ...]) -> tuple[int, float]:
        """``(tries, base value)`` of one action or of a group of actions pooled together: the learned goal
        probability when ``goal`` is given, else the mean novelty reward."""
        n, acc = 0, 0.0
        for a in group:
            cnt = self.work.buttons.get(ctx, {}).get(a)
            if cnt is None or cnt.total <= 0:
                continue
            n += int(cnt.total)
            if goal:
                acc += sum(cnt.c.get(o, 0.0) for o in goal)
            else:
                st = self.work.values.get(ctx, {}).get(a)
                acc += 0.0 if st is None else st.mean * cnt.total
        return n, (acc / n if n else 0.0)

    def _ucb_pick(self, ctx: str, actions: list[str], goal: tuple[str, ...] = ()) -> str:
        """UCB over (context, button): unseen buttons first (random order), then the learned goal probability
        (``goal`` outcomes) or the novelty value, plus an exploration bonus; useless buttons are dropped.

        The touch arms are pooled into one extra entry (the touch screen is one more way to act, so its many cells
        do not drown the pad). When that entry wins, the cell is picked among the arms by the same rule."""
        buttons = [a for a in actions if not a.startswith(TOUCH_PREFIX)]
        cells = [a for a in actions if a.startswith(TOUCH_PREFIX)]
        live_b = [a for a in buttons if not self._is_dead(ctx, a)] or buttons
        live_c = [a for a in cells if not self._is_dead(ctx, a)] or cells
        groups: list[list[str]] = [[a] for a in live_b]
        if live_c and not (groups and self._touch_is_dead(ctx, live_c)):
            groups.append(live_c)
        total = sum(self._n_live(ctx, g) for g in groups) + 1
        scores = [self._score(ctx, g, goal, total) for g in groups]
        best = max(scores)
        tied = [g for g, sc in zip(groups, scores) if sc >= best - 1e-9]
        pick = tied[int(self.rng.integers(len(tied)))]
        if pick is live_c:
            return self._ucb_cells(ctx, pick, goal)
        return pick[0]

    def _touch_is_dead(self, ctx: str, cells: list[str]) -> bool:
        """Touching has been tried on every offered cell, enough times, and nothing happened."""
        n = sum(self._n_tried(ctx, a) for a in cells)
        nothing = sum(self.work.buttons[ctx][a].c.get("nothing", 0.0) for a in cells if self._n_tried(ctx, a) > 0)
        return n >= DEAD_MIN_N * len(cells) and nothing / n >= DEAD_SHARE

    def _ucb_cells(self, ctx: str, cells: list[str], goal: tuple[str, ...]) -> str:
        total = sum(self._n_live(ctx, [a]) for a in cells) + 1
        scores = [self._score(ctx, [a], goal, total) for a in cells]
        best = max(scores)
        tied = [a for a, sc in zip(cells, scores) if sc >= best - 1e-9]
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
            if self._arms:
                pool.append(TOUCH_PREFIX)  # the touch screen counts as one more "button"; the cell is drawn next
            pick = pool[int(self.rng.integers(len(pool)))]
            if pick == TOUCH_PREFIX:
                names = list(self._arms)
                pick = names[int(self.rng.integers(len(names)))]
            return pick
        if ctx == "field":
            return self._choose_field(core)
        arms = list(self._arms)
        if ctx == "text":
            return self._ucb_pick(ctx, core + arms, goal=("text_advanced",))
        if ctx in ("menu", "battle_menu") and self._menu_run >= MENU_RUN_EXIT:
            closer = self.work.button_for(ctx, "menu_closed", core, min_n=1)
            if closer is not None and float(self.rng.random()) < 0.5:
                return closer
        actions = core + arms + ([WAIT] if ctx in ("blank", "scene", "battle") else [])
        return self._ucb_pick(ctx, actions)

    def _choose_field(self, core: list[str]) -> str:
        dirs = [d for d in DIRS if d in core]
        others = [b for b in core if b not in DIRS] + list(self._arms)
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
