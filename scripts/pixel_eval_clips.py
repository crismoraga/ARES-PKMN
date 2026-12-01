"""Accuracy of ``ares_u.pixel.vision`` on the labelled clips of ``scripts/pixel_make_clips.py``.

    .venv/Scripts/python.exe scripts/pixel_eval_clips.py            # per-console table

Used by ``tests/test_pixel_vision.py`` (the same functions, asserted against thresholds). Clips missing =>
empty results (the tests skip).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ares_u.pixel import vision as V  # noqa: E402

CLIPS = ROOT / "artifacts" / "pixel" / "clips"
CONSOLES: dict[str, tuple[str, ...]] = {
    "GB (gen1 Rojo)": ("rojo",), "GBC (gen2 Cristal)": ("cristal",), "GBA (gen3 FR+Em)": ("firered", "emerald"),
    "NDS (gen4/5)": ("platino", "heartgold", "negro", "negro2")}
CONF_MIN = 0.3
BANNER_TAGS = {"cherrygrove", "cristal_cherrygrove"}
# (horizontal, vertical) tolerance in px around -16 x tiles moved. NDS: perspective makes one vertical step
# 11-15 px (Platino ~14, HeartGold ~12) while a horizontal step is 16-17.
SHIFT_TOL = {"rojo": (0, 0), "cristal": (0, 0), "firered": (0, 0), "emerald": (0, 0), "platino": (3, 5),
             "heartgold": (3, 6), "negro": (3, 6), "negro2": (3, 6)}


@dataclass
class Clip:
    name: str
    game: str
    label: str
    frames: np.ndarray
    pos: np.ndarray
    hp: np.ndarray
    inbattle: np.ndarray
    bounds: np.ndarray
    meta: dict[str, Any]


def iter_clips(games: tuple[str, ...], labels: tuple[str, ...] | None = None) -> Iterator[Clip]:
    for game in games:
        for path in sorted(CLIPS.glob(f"{game}_*.npz")):
            with np.load(path) as d:
                label = str(d["label"])
                frames = d["frames"]
                if label == "map_change":
                    # RAM only says the map id changed. A warp shows a fade (some frame of the clip is a flat
                    # fill); a map *connection* just keeps scrolling: that is not a transition.
                    top = frames[:, :192] if frames.shape[1] > 2 * frames.shape[2] // 3 * 2 and frames.shape[1] == 384 else frames
                    flat = (top.reshape(len(top), -1, 3).astype(np.float32).std(axis=(1, 2)) < 6.0).any()
                    label = "map_change" if flat else "connection"
                if labels is not None and label not in labels:
                    continue
                yield Clip(path.stem, game, label, frames, d["pos"], d["hp"], d["inbattle"], d["bounds"],
                           json.loads(str(d["meta"])))


def available() -> bool:
    return CLIPS.exists() and any(CLIPS.glob("*.npz"))


@dataclass
class Counter:
    n: int = 0
    ok: int = 0
    extra: dict[str, float] = field(default_factory=lambda: defaultdict(float))

    def add(self, good: bool) -> None:
        self.n += 1
        self.ok += int(good)

    @property
    def rate(self) -> float:
        return self.ok / self.n if self.n else float("nan")


# ------------------------------------------------------------------------------------------ motion
def motion_pairs(clip: Clip) -> Iterator[tuple[int, int, tuple[int, int] | None]]:
    """Agent-step pairs ``(i, j, expected_dpos)`` of a walk/bump/idle clip; ``None`` when the pair spans a map
    change or a battle (not a scroll test)."""
    b, pos = clip.bounds, clip.pos
    prev_big = False
    for k in range(len(b) - 1):
        i, j = int(b[k]), int(b[k + 1])
        if clip.inbattle[i:j + 1].any() or tuple(pos[i][:2]) != tuple(pos[j][:2]):
            prev_big = False
            yield i, j, None
            continue
        dpos = (int(pos[j][2] - pos[i][2]), int(pos[j][3] - pos[i][3]))
        big = max(abs(dpos[0]), abs(dpos[1])) >= 2  # RAM moved two tiles: the animation spills into the next pair
        yield i, j, (None if (big or prev_big) else dpos)
        prev_big = big


def eval_motion(games: tuple[str, ...]) -> dict[str, Counter]:
    """``shift``: correct (dx, dy) within the console tolerance (all pairs); ``shift_conf``: same among pairs
    with confidence >= CONF_MIN; ``kind``: scroll/still-or-animated classification at CONF_MIN;
    ``zero``: bump+idle pairs reported as a zero shift."""
    out = {k: Counter() for k in ("shift", "shift_conf", "kind", "zero", "bump_anim")}
    for clip in iter_clips(games, ("walk", "bump", "idle")):
        tol = SHIFT_TOL[clip.game]
        for i, j, dpos in motion_pairs(clip):
            if dpos is None:
                continue
            exp = (-16 * dpos[0], -16 * dpos[1])
            est = V.analyse_scroll(clip.frames[i], clip.frames[j])
            good = abs(est.dx - exp[0]) <= tol[0] and abs(est.dy - exp[1]) <= tol[1]
            out["shift"].add(good)
            if est.confidence >= CONF_MIN:
                out["shift_conf"].add(good)
            motion = V.estimate_motion(clip.frames[i], clip.frames[j], CONF_MIN)
            moved = dpos != (0, 0)
            out["kind"].add(motion.kind == "scroll" if moved else motion.kind in ("still", "animated"))
            if not moved:
                out["zero"].add((est.dx, est.dy) == (0, 0))
    return out


def eval_transitions(games: tuple[str, ...]) -> dict[str, Counter]:
    """``map_change``/``battle_start`` clips: some pair flagged (recall); ``false_pos``: walk/bump/idle pairs
    flagged although nothing changed place."""
    out = {k: Counter() for k in ("map_change", "battle_start", "false_pos")}
    for clip in iter_clips(games, ("connection",)):  # seamless map connections: nothing may be flagged
        for i, j in zip(clip.bounds[:-1], clip.bounds[1:], strict=False):
            out["false_pos"].add(V.transition_kind(clip.frames[int(i)], clip.frames[int(j)]) == "none")
    for clip in iter_clips(games, ("map_change", "battle_start")):
        stride = 24
        idx = list(range(0, len(clip.frames) - stride, 8 if clip.label == "battle_start" else stride))
        if clip.label == "map_change":
            idx = [int(i) for i in clip.bounds[:-1]]
            pairs = [(i, int(j)) for i, j in zip(idx, clip.bounds[1:], strict=False)]
        else:
            pairs = [(i, i + stride) for i in idx]
        flagged = any(V.transition_kind(clip.frames[i], clip.frames[j]) != "none" for i, j in pairs)
        out[clip.label].add(flagged)
    for clip in iter_clips(games, ("walk", "bump", "idle")):
        for i, j, dpos in motion_pairs(clip):
            if dpos is not None:
                out["false_pos"].add(V.transition_kind(clip.frames[i], clip.frames[j]) == "none")  # ok = no flag
    return out


# ------------------------------------------------------------------------------------------ boxes
def eval_text_box(games: tuple[str, ...]) -> dict[str, Counter]:
    """``present``: a dialog box is found where one is open (dialog clips after the A press, dialog_advance
    clips at start); ``absent``: no box in overworld frames (walk/bump/idle clips) and in the first frame of
    dialog clips; ``advance``: ``text_box_changed`` fires on at least one step of every dialog_advance clip
    and never on two identical frames."""
    out = {k: Counter() for k in ("present", "absent", "advance", "static")}
    for clip in iter_clips(games, ("dialog",)):
        out["absent"].add(V.text_box(clip.frames[0]) is None)
        out["present"].add(V.text_box(clip.frames[min(64, len(clip.frames) - 1)]) is not None)
    for clip in iter_clips(games, ("dialog_advance",)):
        out["present"].add(any(V.text_box(clip.frames[t]) is not None for t in (0, 16, 32, 48, 64) if t < len(clip.frames)))
        out["advance"].add(any(V.text_box_changed(clip.frames[int(i)], clip.frames[int(j)])
                               for i, j in zip(clip.bounds[:-1], clip.bounds[1:], strict=False)))
        out["static"].add(not V.text_box_changed(clip.frames[0], clip.frames[0].copy()))
    for clip in iter_clips(games, ("walk", "bump", "idle")):
        if clip.meta.get("tag") in BANNER_TAGS:
            continue  # the place-name banner of a new area is itself a framed text box
        for k, (i, j, dpos) in enumerate(motion_pairs(clip)):
            if dpos is not None and k % 2 == 0:
                out["absent"].add(V.text_box(clip.frames[j]) is None)
    return out


def eval_cursor(games: tuple[str, ...]) -> dict[str, Counter]:
    """Menu clips (open the menu, press DOWN k times): exactly one cursor glyph per settled frame, moving down
    (or wrapping to the top) at every press."""
    out = {"single": Counter(), "moves": Counter()}
    for clip in iter_clips(games, ("menu",)):
        if clip.game in CONSOLES["NDS (gen4/5)"]:
            continue  # gen 4/5 menus are touch icon grids on the bottom screen: no arrow glyph
        ys = []
        for b in clip.bounds[1:]:
            marks = V.cursor_marks(clip.frames[int(b)])
            out["single"].add(len(marks) == 1)
            ys.append(marks[0][1] if len(marks) == 1 else None)
        for a, b2 in zip(ys[:-1], ys[1:], strict=False):
            out["moves"].add(a is not None and b2 is not None and b2 != a)
        # monotone down (allowing one wrap)
        if all(y is not None for y in ys) and len(ys) > 2:
            downs = sum(1 for a, b2 in zip(ys[:-1], ys[1:], strict=False) if b2 > a)  # type: ignore[operator]
            out["moves"].extra["monotone_clips"] += int(downs >= len(ys) - 2)
            out["moves"].extra["clips"] += 1
    return out


# ------------------------------------------------------------------------------------------ HP bars
def _ratio(hp: int, mx: int) -> float:
    return hp / mx if mx > 0 else float("nan")


def eval_hp(games: tuple[str, ...]) -> dict[str, Counter]:
    """For every sampled in-battle frame where the RAM HP is valid: the matching bar's fill must lie within
    the RAM envelope (min/max over +-30 frames: the bar animates while the RAM value jumps) +-0.04
    (``fill``), the colour class must match the HP ratio (>1/2 green, >1/5 yellow, else red; stable frames
    only, ``color``), and over a damage sequence the fill never rises (``monotone``)."""
    out = {k: Counter() for k in ("fill", "color", "monotone", "detect")}
    for clip in iter_clips(games, ("battle_hp",)):
        n = len(clip.frames)
        h = clip.frames.shape[1]
        if clip.frames.shape[1] > clip.frames.shape[2]:  # stacked NDS: split at the screen boundary
            h = clip.frames.shape[1] // 2
        series: dict[str, list[float]] = {"enemy": [], "player": []}
        for t in range(0, n, 24):
            if not clip.inbattle[t]:
                continue
            e_hp, e_mx, p_hp, p_mx = (int(v) for v in clip.hp[t])
            if e_mx <= 0 or p_mx <= 0 or e_hp > e_mx or p_hp > p_mx or e_hp == 0 or p_hp == 0:
                continue  # RAM not meaningful (intro, fainted: the screen is already elsewhere)
            bars = V.hp_bars(clip.frames[t])
            if not bars:
                continue  # battle intro / message-only frames: nothing to read yet
            if len(bars) > 3:
                continue  # party / summary screens
            lo, hi = max(0, t - 30), min(n, t + 31)
            for side, hp_i, mx_i in (("enemy", 0, 1), ("player", 2, 3)):
                ratios = [_ratio(int(x[hp_i]), int(x[mx_i])) for x in clip.hp[lo:hi] if x[mx_i] > 0 and x[hp_i] <= x[mx_i]]
                if not ratios:
                    continue
                cand = [b for b in bars if (b.box.y0 < h / 2) == (side == "enemy")]
                if side == "enemy" and clip.frames.shape[2] >= 240:  # GBA: enemy on the left, player right
                    cand = [b for b in cand if b.box.x0 < clip.frames.shape[2] / 2]
                if side == "player" and clip.frames.shape[2] >= 240:
                    cand = [b for b in bars if b.box.x0 >= clip.frames.shape[2] / 2]
                cur = _ratio(int(clip.hp[t][hp_i]), int(clip.hp[t][mx_i]))
                if not cand:
                    out["detect"].add(False)
                    continue
                out["detect"].add(True)
                bar = cand[0]
                out["fill"].add(min(ratios) - 0.04 <= bar.fill <= max(ratios) + 0.04)
                if max(ratios) - min(ratios) < 0.01:  # stable frame
                    # the games pick the colour from the bar's pixel count (e.g. 27 of 48), so a ratio within
                    # 0.08 of a threshold may legitimately show either neighbouring colour
                    allowed = {c for c, lo_, hi_ in (("green", 0.5, 2.0), ("yellow", 0.2, 0.5), ("red", -1.0, 0.2))
                               if lo_ - 0.08 < cur <= hi_ + 0.08}
                    out["color"].add(bar.color in allowed)
                series[side].append(bar.fill)
        for vals in series.values():
            for a, b in zip(vals[:-1], vals[1:], strict=False):
                out["monotone"].add(b <= a + 0.04)
    return out


# ------------------------------------------------------------------------------------------ signature
def signature_samples(games: tuple[str, ...]) -> list[tuple[str, str, np.ndarray]]:
    """Labelled screens ``(clip, class, signature)``: overworld (walk/bump/idle), battle (battle_hp clips and
    battle message boxes), menu (arrow menus after opening), dialog (A-opened message boxes)."""
    samples: list[tuple[str, str, np.ndarray]] = []
    for clip in iter_clips(games):
        if clip.label in ("walk", "bump", "idle"):
            cls, idx = "overworld", range(0, len(clip.frames), 24)
        elif clip.label == "battle_hp":
            cls, idx = "battle", [t for t in range(0, len(clip.frames), 120) if clip.inbattle[t]]
        elif clip.label == "menu" and clip.game not in CONSOLES["NDS (gen4/5)"]:
            cls, idx = "menu", range(int(clip.meta.get("opened", 36)), len(clip.frames), 10)
        elif clip.label == "dialog":
            cls, idx = "dialog", range(64, len(clip.frames), 40)
        elif clip.label == "dialog_advance":
            cls, idx = ("battle" if clip.inbattle[0] else "dialog"), range(0, len(clip.frames), 40)
        else:
            continue
        for t in idx:
            samples.append((clip.name, cls, V.frame_signature(clip.frames[t])))
    return samples


def eval_signature(games: tuple[str, ...], confusion: dict[str, dict[str, int]] | None = None) -> Counter:
    """3-nearest-neighbour classification of the screen type from ``frame_signature``, leave-one-clip-out
    (neighbours never come from the clip of the query frame); only classes recorded in >= 2 clips count."""
    samples = signature_samples(games)
    clips_per_class: dict[str, set[str]] = defaultdict(set)
    for name, cls, _ in samples:
        clips_per_class[cls].add(name)
    keep = {c for c, names in clips_per_class.items() if len(names) >= 2}
    samples = [s for s in samples if s[1] in keep]
    result = Counter()
    if len(keep) < 2:
        return result
    names = [s[0] for s in samples]
    classes = [s[1] for s in samples]
    x = np.stack([s[2] for s in samples])
    dist = np.linalg.norm(x[:, None] - x[None], axis=2)
    for i, (name, cls) in enumerate(zip(names, classes, strict=True)):
        masked = np.where(np.array([n2 != name for n2 in names]), dist[i], np.inf)
        nearest = np.argsort(masked)[:3]
        votes: dict[str, int] = defaultdict(int)
        for j in nearest:
            votes[classes[int(j)]] += 1
        pred = max(votes, key=lambda c: votes[c])
        result.add(pred == cls)
        if confusion is not None:
            confusion.setdefault(cls, {}).setdefault(pred, 0)
            confusion[cls][pred] += 1
    return result


def table() -> str:
    lines = ["| console | scroll dx,dy (all pairs) | scroll (conf>=%.1f) | zero shift bump/idle | motion kind | transitions "
             "(map/battle/no-FP) | text box present/absent | cursor single | HP fill in envelope / colour | signature |"
             % CONF_MIN, "|" + "---|" * 10]
    for name, games in CONSOLES.items():
        m, t, b, c, h = (eval_motion(games), eval_transitions(games), eval_text_box(games), eval_cursor(games),
                         eval_hp(games))
        sig = eval_signature(games)

        def pct(c_: Counter) -> str:
            return f"{100 * c_.rate:.0f}% ({c_.ok}/{c_.n})" if c_.n else "n/a"

        lines.append(f"| {name} | {pct(m['shift'])} | {pct(m['shift_conf'])} | {pct(m['zero'])} | {pct(m['kind'])} | "
                     f"{pct(t['map_change'])} / {pct(t['battle_start'])} / {pct(t['false_pos'])} | "
                     f"{pct(b['present'])} / {pct(b['absent'])} | {pct(c['single'])} | {pct(h['fill'])} / {pct(h['color'])} | "
                     f"{pct(sig)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table())
