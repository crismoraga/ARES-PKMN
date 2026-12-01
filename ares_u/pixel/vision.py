"""Game-agnostic computer vision for the pixel Pokemon agent (RGB frames in, structure out).

Everything here works on plain ``numpy`` RGB frames (``(H, W, 3)`` uint8; ``(H, W)`` grey is accepted) and
uses *no game specific constant*: no palettes, no addresses, no per-game pixel coordinates. Thresholds are
either fractions of the frame size (the console's native resolution is the only scale reference), fractions
of the frame's own contrast, or universal luma values (black and white). The same code therefore runs on
GB/GBC (160x144), GBA (240x160) and NDS (256x192, or both screens stacked as 256x384) frames of
generations 1-5.

Conventions
-----------
* Boxes are ``Box(x0, y0, x1, y1)`` with exclusive ``x1``/``y1``, in pixels of the frame that was passed in
  (for a stacked NDS frame: of the stacked frame).
* ``scroll_shift`` returns the displacement of the *background content* between two frames: walking right
  makes the map slide left, so ``dx < 0`` (the player's own movement is ``-dx, -dy``; see ``Motion``).
* All functions are pure and never touch the emulator, a ROM, or RAM.

Public API: ``scroll_shift``, ``estimate_motion``, ``transition_kind``, ``text_box``, ``find_boxes``,
``text_box_changed``, ``hp_bars``, ``cursor_marks``, ``frame_signature``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage, signal

Frame = NDArray[np.uint8]
Float = NDArray[np.float64]

TransitionKind = Literal["none", "fade_black", "fade_white", "cut"]
MotionKind = Literal["scroll", "still", "animated", "transition", "unknown"]

RICH_COLOURS = 96  # distinct 15-bit colours above which a screen is a filtered/3D scene (GB<14, GBA<75, NDS>105)
BLANK_STD = 8.0 / 255.0  # luma std below which a screen is a flat fill (the fade of every generation)
SIGNATURE_DIM = 416  # per screen
_EDGE_BINS = 8


# ================================================================================================ basics
def as_rgb(frame: NDArray[np.generic]) -> Frame:
    """``(H, W)`` / ``(H, W, 3|4)`` array to contiguous ``(H, W, 3)`` uint8."""
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"frame must be (H, W) or (H, W, 3|4), got {arr.shape}")
    arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def luma(frame: NDArray[np.generic]) -> Float:
    """Rec.601 luma in [0, 1]."""
    rgb = as_rgb(frame).astype(np.float64)
    out: Float = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255.0
    return out


def is_stacked(frame: NDArray[np.generic]) -> bool:
    """True for two NDS screens stacked vertically (aspect height/width about 1.5)."""
    h, w = frame.shape[:2]
    return h > 1.2 * w


def screens(frame: NDArray[np.generic]) -> list[tuple[int, Frame]]:
    """``[(y_offset, screen_rgb), ...]``: one entry for single-screen consoles, two for a stacked NDS frame."""
    rgb = as_rgb(frame)
    if is_stacked(rgb):
        half = rgb.shape[0] // 2
        return [(0, rgb[:half]), (half, rgb[half:2 * half])]
    return [(0, rgb)]


def main_screen(frame: NDArray[np.generic]) -> Frame:
    """The gameplay screen: the whole frame, or the top screen of a stacked NDS frame."""
    return screens(frame)[0][1]


def step_px(frame: NDArray[np.generic]) -> int:
    """Pixels of one overworld step on this console: 16 whenever the native size is a multiple of 16
    (GB 160x144, GBA 240x160, NDS 256x192); otherwise 8."""
    h, w = main_screen(frame).shape[:2]
    return 16 if (h % 16 == 0 and w % 16 == 0) else 8


@dataclass(frozen=True)
class Box:
    """Axis-aligned rectangle, exclusive ``x1``/``y1``. ``inner`` is the near-uniform interior (without the
    frame), ``polarity`` its brightness class, ``score`` in [0, 1] how frame-like the rectangle is."""

    x0: int
    y0: int
    x1: int
    y1: int
    score: float = 1.0
    polarity: str = "light"
    inner: tuple[int, int, int, int] | None = None

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.x1, self.y1)

    def inner_or_self(self) -> tuple[int, int, int, int]:
        return self.inner if self.inner is not None else self.as_tuple()


def _iou(a: Box, b: Box) -> float:
    ix = max(0, min(a.x1, b.x1) - max(a.x0, b.x0))
    iy = max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def _color_key(rgb: Frame) -> NDArray[np.int32]:
    """15-bit colour key (5 bits per channel): exact for console palettes, tolerant to 3-bit noise."""
    r = rgb[..., 0].astype(np.int32) >> 3
    g = rgb[..., 1].astype(np.int32) >> 3
    b = rgb[..., 2].astype(np.int32) >> 3
    key: NDArray[np.int32] = (r << 10) | (g << 5) | b
    return key


def _key_rgb(key: int) -> NDArray[np.int32]:
    return np.array([(key >> 10) & 31, (key >> 5) & 31, key & 31], dtype=np.int32) * 8 + 4


def _key_dist(k1: int, k2: int) -> int:
    return int(np.abs(_key_rgb(k1) - _key_rgb(k2)).max())


# ================================================================================================ scroll
@dataclass(frozen=True)
class ScrollEstimate:
    """Result of ``analyse_scroll``. ``match`` is the fraction of textured pixels of the previous frame
    that reappear unchanged after the best shift, ``match_still`` the same for zero shift, ``textured`` the
    number of textured pixels used (0: blank frame, nothing to measure)."""

    dx: int
    dy: int
    confidence: float
    match: float
    match_still: float
    textured: int
    second: float
    unexplained: float = 0.0


def _centre_mask(h: int, w: int, frac: tuple[float, float]) -> NDArray[np.bool_]:
    mw, mh = max(1, int(round(w * frac[0]))), max(1, int(round(h * frac[1])))
    x0, y0 = (w - mw) // 2, (h - mh) // 2
    mask = np.zeros((h, w), dtype=bool)
    mask[y0:y0 + mh, x0:x0 + mw] = True
    return mask


def _colour_count(rgb: Frame) -> int:
    return int(np.unique(_color_key(rgb)).size)


def _texture_mask(a: Float) -> NDArray[np.bool_]:
    """Pixels sitting on an edge (neighbour luma differs by a fraction of the frame's own contrast)."""
    lo, hi = np.percentile(a, [2, 98])
    thr = max(0.02, 0.12 * float(hi - lo))
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    gx[:, :-1] = np.abs(a[:, 1:] - a[:, :-1])
    gy[:-1, :] = np.abs(a[1:, :] - a[:-1, :])
    gx[:, 1:] = np.maximum(gx[:, 1:], gx[:, :-1])
    gy[1:, :] = np.maximum(gy[1:, :], gy[:-1, :])
    out: NDArray[np.bool_] = np.maximum(gx, gy) > thr
    return out


def _corr(f: Float, g: Float) -> Float:
    """Cross-correlation ``sum_p f(p) g(p + lag)`` for all lags (full mode)."""
    out: Float = signal.fftconvolve(g, f[::-1, ::-1], mode="full")
    return out


def _edge_energy(rgb: Frame) -> Float:
    """Blurred gradient magnitude of the luma: tint-invariant structure for rich-colour (NDS 3D) frames."""
    x = ndimage.gaussian_filter(luma(rgb), 1.0)
    out: Float = np.hypot(ndimage.sobel(x, axis=1), ndimage.sobel(x, axis=0))
    return out


def _analyse_soft(a_rgb: Frame, b_rgb: Frame, reach: int, mask_frac: tuple[float, float]) -> ScrollEstimate:
    """Scroll estimate for rich-colour frames (NDS): masked normalised cross-correlation of edge-energy maps
    at every axis-aligned lag. Perspective (the ground foreshortens: a vertical step is fewer pixels than a
    horizontal one) and filtered textures make pixel-exact matching useless there, but the correlation
    peak is sharp enough to separate a scroll (peak well above the zero-lag value) from standing still."""
    h, w = a_rgb.shape[:2]
    fa, fb = _edge_energy(a_rgb), _edge_energy(b_rgb)
    weight = ~_centre_mask(h, w, mask_frac)
    n_pix = int(weight.sum())

    def ncc(d: tuple[int, int]) -> float | None:
        dx, dy = d
        x0, x1 = max(0, -dx), min(w, w - dx)
        y0, y1 = max(0, -dy), min(h, h - dy)
        sel = weight[y0:y1, x0:x1] & weight[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        if int(sel.sum()) < 0.4 * n_pix:
            return None
        u, v = fa[y0:y1, x0:x1][sel], fb[y0 + dy:y1 + dy, x0 + dx:x1 + dx][sel]
        u, v = u - u.mean(), v - v.mean()
        den = float(np.sqrt((u * u).sum() * (v * v).sum()))
        return float((u * v).sum() / den) if den > 1e-9 else None

    score: dict[tuple[int, int], float] = {}
    for d in [(0, 0)] + [(k, 0) for k in range(-reach, reach + 1) if k] + [(0, k) for k in range(-reach, reach + 1) if k]:
        r = ncc(d)
        if r is not None:
            score[d] = r
    if (0, 0) not in score or len(score) < 5:
        return ScrollEstimate(0, 0, 0.0, 0.0, 0.0, n_pix, 0.0)
    z = score[(0, 0)]
    if z >= 0.9:  # identical up to sprites
        return ScrollEstimate(0, 0, 1.0, z, z, n_pix, 0.0)
    moved = {d: r for d, r in score.items() if d != (0, 0)}
    best = max(moved, key=lambda d: (moved[d], -abs(d[0]) - abs(d[1])))
    peak = moved[best]
    # the nearest competing peak: any lag farther than 3 px from the best one (the main lobe is broad)
    far = [r for d, r in moved.items() if abs(d[0] - best[0]) + abs(d[1] - best[1]) > 3]
    rival = max(far) if far else 0.0
    base = max(z, rival)
    if peak >= 0.4 and peak >= z + 0.2:
        conf = max(0.0, min(1.0, (peak - base) / 0.3))
        if max(abs(best[0]), abs(best[1])) >= reach:
            conf *= 0.5
        return ScrollEstimate(best[0], best[1], conf, peak, z, n_pix, rival)
    return ScrollEstimate(0, 0, max(0.0, min(1.0, (z - 0.5) / 0.4)), z, z, n_pix, peak)


def analyse_scroll(prev: NDArray[np.generic], cur: NDArray[np.generic], max_shift: int | None = None,
                   mask_frac: tuple[float, float] = (0.22, 0.34), axis_aligned: bool = True) -> ScrollEstimate:
    """Estimate the integer background displacement ``(dx, dy)`` that maps ``prev`` onto ``cur``
    (``cur(p + d) ~ prev(p)``).

    Every candidate shift in ``[-R, R]`` along the axes (all of ``[-R, R]^2`` when ``axis_aligned`` is
    False, pre-ranked by an FFT masked-SSD map) is scored with a robust measure: the fraction of *textured*
    pixels of ``prev`` (outside the centre box, where the player sprite stays) whose colour is unchanged in
    ``cur``. That tolerates moving NPCs, animated tiles, static overlays and text. Confidence combines how
    much the winner beats the best alternative and how good the winner is, so a repetitive background (a
    field of grass) yields a low value instead of a wrong shift. Rich-colour screens (more than
    ``RICH_COLOURS`` distinct colours: NDS 3D scenes, where pixel-exact matching is useless) use masked
    normalised cross-correlation of edge-energy maps instead (``_analyse_soft``).
    """
    a_rgb, b_rgb = main_screen(prev), main_screen(cur)
    if a_rgb.shape != b_rgb.shape:
        return ScrollEstimate(0, 0, 0.0, 0.0, 0.0, 0, 0.0)
    h, w = a_rgb.shape[:2]
    reach = max_shift if max_shift is not None else max(8, min(h, w) // 4)
    reach = int(min(reach, min(h, w) // 2 - 1))
    if axis_aligned and _colour_count(a_rgb) > RICH_COLOURS:
        return _analyse_soft(a_rgb, b_rgb, reach, mask_frac)
    a = luma(a_rgb)
    weight = ~_centre_mask(h, w, mask_frac)
    tex = _texture_mask(a) & weight

    cands: list[tuple[int, int]] = [(0, 0)]
    for k in range(1, reach + 1):
        cands.extend([(k, 0), (-k, 0), (0, k), (0, -k)])
    if not axis_aligned:
        b = luma(b_rgb)
        wf = weight.astype(np.float64)
        n_ov = _corr(wf, wf)
        ssd = _corr(a * a * wf, wf) - 2.0 * _corr(a * wf, b * wf) + _corr(wf, b * b * wf)
        ys, xs = slice(h - 1 - reach, h + reach), slice(w - 1 - reach, w + reach)
        msd = np.where(n_ov[ys, xs] >= 0.5 * wf.sum(), ssd[ys, xs] / np.maximum(n_ov[ys, xs], 1.0), np.inf)
        lag = np.arange(-reach, reach + 1)
        for _ in range(24):
            iy, ix = np.unravel_index(int(np.argmin(msd)), msd.shape)
            if not np.isfinite(msd[iy, ix]):
                break
            d = (int(lag[ix]), int(lag[iy]))
            if d not in cands:
                cands.append(d)
            msd[max(0, int(iy) - 1):int(iy) + 2, max(0, int(ix) - 1):int(ix) + 2] = np.inf

    n_tex = int(tex.sum())
    lo, hi = np.percentile(a, [2, 98])
    tol = int(np.clip(0.10 * float(hi - lo) * 255.0, 6, 28))
    min_tex = max(24, int(0.003 * h * w))
    if n_tex < min_tex:
        return ScrollEstimate(0, 0, 0.0, 0.0, 0.0, n_tex, 0.0)
    la = np.rint(a * 255.0).astype(np.int16)
    lb = np.rint(luma(b_rgb) * 255.0).astype(np.int16)
    # Rich-colour frames (NDS 3D scenes: filtered textures, perspective) never reproduce pixel-exactly after a
    # scroll; there a pixel matches when its luma lies within the 3x3 neighbourhood range of the target.
    soft = _colour_count(a_rgb) > RICH_COLOURS
    if soft:
        # also tint-invariant (day/night palettes, fades): compare the high-pass of the luma
        la = np.rint((a - ndimage.uniform_filter(a, size=9)) * 255.0).astype(np.int16)
        lb = np.rint((luma(b_rgb) - ndimage.uniform_filter(luma(b_rgb), size=9)) * 255.0).astype(np.int16)
        tol = 12
        lb_lo = ndimage.minimum_filter(lb, size=3)
        lb_hi = ndimage.maximum_filter(lb, size=3)
    else:
        lb_lo = lb_hi = lb
    # pixels of prev explained by "nothing moved"; what is left (U) must be explained by a scroll
    still = (la >= lb_lo - tol) & (la <= lb_hi + tol)
    m0 = still & tex
    f0 = float(m0.sum()) / n_tex
    if f0 >= 0.985:  # identical up to a few sprites: no shift can explain such an exact match
        return ScrollEstimate(0, 0, 1.0, f0, f0, n_tex, 0.0)
    unexplained = tex & ~still
    n_u = int(unexplained.sum())

    def explained(d: tuple[int, int], region: NDArray[np.bool_]) -> tuple[NDArray[np.bool_], int] | None:
        """Pixels of ``region`` (in prev coordinates) that reappear at ``p + d``, and how many of them have a
        valid, unmasked target (content leaving or entering the screen cannot be explained by any shift)."""
        dx, dy = d
        x0, x1 = max(0, -dx), min(w, w - dx)
        y0, y1 = max(0, -dy), min(h, h - dy)
        if x1 - x0 < w // 2 or y1 - y0 < h // 2:
            return None
        sel = region[y0:y1, x0:x1] & weight[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        valid = int(sel.sum())
        a_reg = la[y0:y1, x0:x1]
        ok = ((a_reg >= lb_lo[y0 + dy:y1 + dy, x0 + dx:x1 + dx] - tol)
              & (a_reg <= lb_hi[y0 + dy:y1 + dy, x0 + dx:x1 + dx] + tol)) & sel
        full = np.zeros((h, w), dtype=bool)
        full[y0:y1, x0:x1] = ok
        return full, valid

    shifted = [d for d in cands if d != (0, 0)]
    f_u: dict[tuple[int, int], float] = {}
    if n_u >= max(24, int(0.018 * h * w)):  # a scroll changes >= ~2% of the screen; local animation less
        for d in shifted:
            res = explained(d, unexplained)
            if res is not None and res[1] >= max(24, 0.3 * n_u):
                f_u[d] = float(res[0].sum()) / res[1]
    if f_u:
        chance = float(np.median(list(f_u.values())))
        order = sorted(f_u, key=lambda d: (-f_u[d], abs(d[0]) + abs(d[1])))
        best = order[0]
        fb = f_u[best]
        res_all = explained(best, tex)
        # the scroll must explain the whole frame at least as well as "nothing moved" does
        f_all = float(res_all[0].sum()) / max(1, res_all[1]) if res_all is not None else 0.0
        if fb >= max(0.5, chance + 0.25) and f_all >= f0 - 0.03:
            res_best = explained(best, unexplained)
            assert res_best is not None
            m_best, valid_best = res_best
            dominance = 1.0
            for alt in order[1:6]:
                res_alt = explained(alt, unexplained)
                if res_alt is None:
                    continue
                m_alt, valid_alt = res_alt
                gap = (fb - f_u[alt]) * min(valid_best, valid_alt)
                disagree = float((m_best ^ m_alt).sum())
                dom_alt = max(0.0, gap / (disagree + 0.03 * n_u))
                if abs(alt[0]) + abs(alt[1]) > abs(best[0]) + abs(best[1]) and f_u[alt] <= fb + 0.02:
                    dom_alt = max(dom_alt, 0.5)  # periodic background: the smaller displacement wins a tie
                dominance = min(dominance, dom_alt)
            quality = max(0.0, min(1.0, (fb - chance) / max(1e-6, 1.0 - chance) / 0.4))
            share = min(1.0, n_u / (0.05 * h * w))  # a small unexplained set is weaker evidence of a scroll
            conf = float(dominance * quality * (0.5 + 0.5 * share))
            if max(abs(best[0]), abs(best[1])) >= reach:
                conf *= 0.5
            second = f_u[order[1]] if len(order) > 1 else 0.0
            return ScrollEstimate(best[0], best[1], conf, fb, f0, n_tex, float(second), n_u / n_tex)
    # no scroll explains the changes: the background stayed (with some local change) or the frames differ
    conf0 = max(0.0, min(1.0, (f0 - 0.6) / 0.3))
    return ScrollEstimate(0, 0, conf0, f0, f0, n_tex, 0.0, n_u / n_tex)


def scroll_shift(prev: NDArray[np.generic], cur: NDArray[np.generic], max_shift: int | None = None,
                 mask_frac: tuple[float, float] = (0.22, 0.34),
                 axis_aligned: bool = True) -> tuple[int, int, float]:
    """Background scroll between two frames as ``(dx, dy, confidence)``.

    ``(dx, dy)`` is the displacement in pixels of the background content (``cur(p + d) ~ prev(p)``): the
    player walking right gives ``dx = -16`` on GB/GBC/GBA and about -16 on NDS (one step is 16 px; on NDS
    the vertical step is shorter because of the perspective: about 14 px on Platino, 12 on HeartGold). ``(0, 0)`` with high
    confidence means the background did not move (idle, bumped into a wall, turned on the spot).
    ``confidence`` is in [0, 1]; it is low when the frames are blank, completely different (transition), or
    the background is too repetitive for the shift to be unique. ``max_shift`` defaults to a quarter of the
    shorter side of the screen; ``axis_aligned`` restricts candidates to horizontal/vertical shifts (the
    grid-based overworld never scrolls diagonally).
    """
    est = analyse_scroll(prev, cur, max_shift, mask_frac, axis_aligned)
    return est.dx, est.dy, est.confidence


# ================================================================================================ transitions
def _luma_stats(frame: NDArray[np.generic]) -> tuple[float, float]:
    ly = luma(main_screen(frame))
    return float(ly.mean()), float(ly.std())


def transition_kind(prev: NDArray[np.generic], cur: NDArray[np.generic],
                    _est: ScrollEstimate | None = None) -> TransitionKind:
    """Classify the change between two frames as a screen transition.

    * ``fade_black`` / ``fade_white``: one of the frames is a flat black/white fill (or the contrast of the
      scene collapses/recovers towards black/white): map changes, doors, fade-ins and fade-outs.
    * ``cut``: most of the screen changed and no shift (not even zero) explains it: a map change without
      fade, battle intro flashes and wipes.
    * ``none``: anything else (a scroll, a dialog opening, an animation, an idle frame).
    """
    a_rgb, b_rgb = main_screen(prev), main_screen(cur)
    if a_rgb.shape != b_rgb.shape:
        return "cut"
    mp, sp = _luma_stats(a_rgb)
    mc, sc = _luma_stats(b_rgb)
    blank_p, blank_c = sp < BLANK_STD, sc < BLANK_STD
    if blank_p or blank_c:
        if blank_p and blank_c:
            m = 0.5 * (mp + mc)
        else:
            m = mc if blank_c else mp
        return "fade_white" if m > 0.5 else "fade_black"
    ratio = sc / max(sp, 1e-3)
    dm = mc - mp
    if abs(dm) > 0.06:
        if ratio < 0.55:  # contrast collapsing towards black or white
            return "fade_white" if dm > 0 else "fade_black"
        if ratio > 1.8:  # recovering from a (partial) fade
            return "fade_black" if dm > 0 else "fade_white"
    est = _est if _est is not None else analyse_scroll(a_rgb, b_rgb)
    changed = float((np.abs(a_rgb.astype(np.int16) - b_rgb.astype(np.int16)).max(axis=2) > 24).mean())
    if est.textured >= 24 and est.match < 0.35 and changed > 0.4:
        return "cut"
    if est.textured < 24 and changed > 0.6:
        return "cut"
    return "none"


@dataclass(frozen=True)
class Motion:
    """What moved between two consecutive observations (see ``estimate_motion``)."""

    kind: MotionKind
    dx: int  # background displacement (content), pixels
    dy: int
    confidence: float
    transition: TransitionKind
    centre_change: float  # fraction of the centre box whose colour changed (player sprite animating)

    @property
    def move_dx(self) -> int:
        """Player/camera displacement in pixels (``-dx``)."""
        return -self.dx

    @property
    def move_dy(self) -> int:
        return -self.dy


def estimate_motion(prev: NDArray[np.generic], cur: NDArray[np.generic], conf_min: float = 0.3,
                    max_shift: int | None = None) -> Motion:
    """Tell apart the four things that can happen after pressing a direction.

    * ``scroll``: the background moved consistently (``dx, dy != 0``): the player stepped.
    * ``animated``: no scroll but the centre (player sprite) changed: a bump into a wall, a turn on the spot,
      or a step where the camera is clamped (room smaller than the screen).
    * ``still``: nothing moved.
    * ``transition``: fade/cut; ``unknown``: the evidence is ambiguous (repetitive or blank background).
    """
    a_rgb, b_rgb = main_screen(prev), main_screen(cur)
    est = analyse_scroll(a_rgb, b_rgb, max_shift)
    trans = transition_kind(a_rgb, b_rgb, est)
    h, w = a_rgb.shape[:2]
    mask = _centre_mask(h, w, (0.22, 0.34))
    diff = np.abs(a_rgb.astype(np.int16) - b_rgb.astype(np.int16)).max(axis=2) > 24
    centre = float(diff[mask].mean()) if mask.any() else 0.0
    if trans != "none":
        kind: MotionKind = "transition"
    elif (est.dx, est.dy) != (0, 0) and est.confidence >= conf_min:
        kind = "scroll"
    elif (est.dx, est.dy) == (0, 0) and est.match_still >= 0.55 and est.confidence >= conf_min:
        kind = "animated" if centre >= 0.004 else "still"
    elif (est.dx, est.dy) == (0, 0) and est.textured < 24 and not diff.any():
        kind = "still"
    else:
        kind = "unknown"
    return Motion(kind, est.dx, est.dy, est.confidence, trans, centre)


# ================================================================================================ boxes
@dataclass(frozen=True)
class _Band:
    """A thin straight line (or a few stacked pixel rows of one colour): ``[a0, a1)`` along the line,
    ``[c0, c1)`` across it, mean RGB colour."""

    a0: int
    a1: int
    c0: int
    c1: int
    color: tuple[int, int, int]


def _runs(rgb: Frame, min_len: int, tol: int) -> list[list[tuple[int, int, tuple[int, int, int]]]]:
    """Per row: horizontal runs (colour changes by at most ``tol`` between neighbours) of length >= min_len."""
    arr = rgb.astype(np.int16)
    brk = np.abs(arr[:, 1:] - arr[:, :-1]).max(axis=2) > tol
    out: list[list[tuple[int, int, tuple[int, int, int]]]] = []
    w = rgb.shape[1]
    for y in range(rgb.shape[0]):
        cuts = np.flatnonzero(brk[y])
        edges = np.concatenate(([0], cuts + 1, [w]))
        row: list[tuple[int, int, tuple[int, int, int]]] = []
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            if b - a >= min_len:
                c = rgb[y, (a + b) // 2]
                row.append((int(a), int(b), (int(c[0]), int(c[1]), int(c[2]))))
        out.append(row)
    return out


def _bands(rgb: Frame, min_len: int, tol: int, max_thick: int) -> list[_Band]:
    """Merge consecutive rows' runs of the same colour and extent into bands no thicker than ``max_thick``."""
    rows = _runs(rgb, min_len, tol)
    open_bands: list[list[int | tuple[int, int, int]]] = []  # [a0, a1, y0, y1, color]
    done: list[_Band] = []
    for y, row in enumerate(rows):
        still: list[list[int | tuple[int, int, int]]] = []
        used = [False] * len(row)
        for band in open_bands:
            a0, a1, y0, y1, col = band
            assert isinstance(a0, int) and isinstance(a1, int) and isinstance(y0, int) and isinstance(y1, int)
            assert isinstance(col, tuple)
            match = -1
            for i, (ra, rb, rc) in enumerate(row):
                if (not used[i] and abs(ra - a0) <= 2 and abs(rb - a1) <= 2
                        and max(abs(rc[k] - col[k]) for k in range(3)) <= tol):
                    match = i
                    break
            if match >= 0:
                used[match] = True
                band[3] = y + 1
                still.append(band)
            elif y1 - y0 <= max_thick:
                done.append(_Band(a0, a1, y0, y1, col))
        for i, (ra, rb, rc) in enumerate(row):
            if not used[i]:
                still.append([ra, rb, y, y + 1, rc])
        open_bands = still
    for band in open_bands:
        a0, a1, y0, y1, col = band
        assert isinstance(a0, int) and isinstance(a1, int) and isinstance(y0, int) and isinstance(y1, int)
        assert isinstance(col, tuple)
        if y1 - y0 <= max_thick:
            done.append(_Band(a0, a1, y0, y1, col))
    return done


def find_boxes(frame: NDArray[np.generic], min_area: float = 0.015, max_boxes: int = 6) -> list[Box]:
    """Framed, near-uniform rectangles (message boxes, menus, command boxes) of every screen.

    A box is a rectangle whose four sides are straight lines of a contrasting colour (the frame) and whose
    interior is dominated by one colour (text pixels allowed). Lines are found structurally (long runs of
    one colour, a few pixels thick), so light-on-dark and dark-on-light boxes, thin or thick frames and any
    palette work alike. Returns boxes of all screens, best score first.
    """
    out: list[Box] = []
    for y_off, scr in screens(frame):
        out.extend(_boxes_in_screen(scr, y_off, min_area))
    out.sort(key=lambda b: (-b.score, -b.area))
    return out[:max_boxes]


def _dominant(key: NDArray[np.int32]) -> tuple[int, float]:
    """Most frequent colour key of a region and its share."""
    counts = np.bincount(key.ravel(), minlength=32768)
    top = int(np.argmax(counts))
    return top, float(counts[top]) / max(1, key.size)


def _boxes_in_screen(rgb: Frame, y_off: int, min_area: float) -> list[Box]:
    h, w = rgb.shape[:2]
    tol = 20
    max_thick = max(3, int(round(min(h, w) / 24)))
    hb = _bands(rgb, max(10, int(0.14 * w)), tol, max_thick)
    rgb_t = np.ascontiguousarray(rgb.transpose(1, 0, 2))
    vb = _bands(rgb_t, max(8, int(0.08 * h)), tol, max_thick)  # (a0,a1) = y range, (c0,c1) = x range
    if len(hb) < 2 or len(vb) < 2:
        return []
    slack = max_thick + 2
    key = _color_key(rgb)
    ha = np.array([(b_.a0, b_.a1, b_.c0, b_.c1) for b_ in hb], dtype=np.int32)
    va = np.array([(b_.a0, b_.a1, b_.c0, b_.c1) for b_ in vb], dtype=np.int32)
    hcol = np.array([b_.color for b_ in hb], dtype=np.int32)
    vcol = np.array([b_.color for b_ in vb], dtype=np.int32)
    min_gap = max(6, int(0.05 * h))
    boxes: list[Box] = []
    for ti, top in enumerate(hb):
        ok = ((ha[:, 2] >= top.c1 + min_gap) & (np.abs(ha[:, 0] - top.a0) <= slack) & (np.abs(ha[:, 1] - top.a1) <= slack))
        for bi in np.flatnonzero(ok):
            bot = hb[int(bi)]
            xa, xb = min(top.a0, bot.a0), max(top.a1, bot.a1)
            span = bot.c0 - top.c1
            cov = np.minimum(va[:, 1], bot.c0) - np.maximum(va[:, 0], top.c1) >= 0.7 * span
            left_m = cov & (np.abs(va[:, 2] - xa) <= slack)
            right_m = cov & (np.abs(va[:, 3] - xb) <= slack)
            if not left_m.any() or not right_m.any():
                continue
            core = key[top.c1:bot.c0, xa + slack:xb - slack]
            if core.size == 0:
                continue
            dom, frac = _dominant(core)
            if frac < 0.45:
                continue
            dom_rgb = _key_rgb(dom)
            if (np.abs(np.array(top.color) - dom_rgb).max() < 48) or (np.abs(np.array(bot.color) - dom_rgb).max() < 48):
                continue
            left_i = np.flatnonzero(left_m & (np.abs(vcol - dom_rgb).max(axis=1) >= 48))
            right_i = np.flatnonzero(right_m & (np.abs(vcol - dom_rgb).max(axis=1) >= 48))
            if left_i.size == 0 or right_i.size == 0:
                continue
            lv = vb[int(max(left_i, key=lambda i: (va[i, 1] - va[i, 0], -va[i, 2])))]
            rv = vb[int(max(right_i, key=lambda i: (va[i, 1] - va[i, 0], va[i, 3])))]
            ix0, iy0, ix1, iy1 = lv.c1, top.c1, rv.c0, bot.c0
            if ix1 - ix0 < 0.12 * w or iy1 - iy0 < 0.04 * h or (ix1 - ix0) * (iy1 - iy0) < min_area * w * h:
                continue
            inner_dom, inner_frac = _dominant(key[iy0:iy1, ix0:ix1])
            if inner_frac < 0.45:
                continue
            rgb_c = _key_rgb(inner_dom)
            lum = float((0.299 * rgb_c[0] + 0.587 * rgb_c[1] + 0.114 * rgb_c[2]) / 255.0)
            boxes.append(Box(lv.c0, top.c0 + y_off, rv.c1, bot.c1 + y_off, min(1.0, inner_frac + 0.3),
                             "light" if lum > 0.5 else "dark", (ix0, iy0 + y_off, ix1, iy1 + y_off)))
        del ti
    # nested duplicates (double frames): keep the outermost box, record the innermost interior
    boxes.sort(key=lambda b_: -b_.area)
    kept: list[Box] = []
    for box in boxes:
        for i, other in enumerate(kept):
            if _iou(box, other) > 0.6:
                if box.inner is not None and (other.inner is None or box.inner[2] - box.inner[0] < other.inner[2] - other.inner[0]):
                    kept[i] = Box(other.x0, other.y0, other.x1, other.y1, max(other.score, box.score), other.polarity,
                                  box.inner)
                break
        else:
            kept.append(box)
    return kept


def text_box(frame: NDArray[np.generic]) -> Box | None:
    """The dialog / message box of the frame, or ``None``.

    A message box is a wide framed rectangle (at least 60% of the screen width, at least twice as wide as
    tall, at most 45% of the screen height) filled with one colour, light or dark, usually at the bottom.
    Among several candidates the lowest, largest one wins. On a stacked NDS frame both screens are searched.
    """
    boxes = find_boxes(frame)
    best: Box | None = None
    best_key = (-1.0, -1.0)
    for scr_y, scr in screens(frame):
        sh, sw = scr.shape[:2]
        for box in boxes:
            cy = box.center[1] - scr_y
            if not (0 <= cy < sh):
                continue
            if box.width < 0.6 * sw or box.height > 0.45 * sh or box.width < 2.0 * box.height:
                continue
            key = (cy / sh + 0.5 * box.score, float(box.area))
            if key > best_key:
                best, best_key = box, key
    return best


def text_box_changed(prev: NDArray[np.generic], cur: NDArray[np.generic]) -> bool:
    """True when the dialog text changed: the box appeared or disappeared, moved, or its interior pixels
    differ. The corner where the blinking "more text" arrow lives is ignored."""
    bp, bc = text_box(prev), text_box(cur)
    if (bp is None) != (bc is None):
        return True
    if bp is None or bc is None:
        return False
    if _iou(bp, bc) < 0.8:
        return True
    pa, pb = as_rgb(prev), as_rgb(cur)
    if pa.shape != pb.shape:
        return True
    x0, y0, x1, y1 = bc.inner_or_self()
    ix0, iy0, ix1, iy1 = bp.inner_or_self()
    x0, y0, x1, y1 = max(x0, ix0), max(y0, iy0), min(x1, ix1), min(y1, iy1)
    if x1 <= x0 or y1 <= y0:
        return True
    diff = np.abs(pa[y0:y1, x0:x1].astype(np.int16) - pb[y0:y1, x0:x1].astype(np.int16)).max(axis=2) > 40
    bh, bw = diff.shape
    diff[int(bh * 0.7):, int(bw * 0.86):] = False  # continue arrow
    return int(diff.sum()) >= max(3, int(0.0008 * bh * bw))


# ================================================================================================ cursor
@dataclass(frozen=True)
class CursorMark:
    x: int
    y: int
    w: int
    h: int
    orientation: str  # "right", "left", "down", "up"
    score: float


def _wedge_orientation(comp: NDArray[np.bool_]) -> tuple[str, float] | None:
    """Orientation and score of a solid triangular wedge, or ``None``."""
    h, w = comp.shape
    if h < 3 or w < 3:
        return None
    fill = float(comp.mean())
    if fill < 0.45 or fill > 0.92:
        return None
    best: tuple[str, float] | None = None
    for name, arr in (("right", comp), ("left", comp[:, ::-1]), ("down", comp.T), ("up", comp.T[:, ::-1])):
        hh, ww = arr.shape
        if hh < 4:
            continue
        flush = float(np.mean(arr[:, 0]))  # flat edge on the left
        widths = arr.sum(axis=1).astype(np.float64)
        ideal = ww * (1.0 - np.abs(2.0 * (np.arange(hh) + 0.5) / hh - 1.0))
        if widths.std() < 1e-6 or ideal.std() < 1e-6:
            continue
        corr = float(np.corrcoef(widths, ideal)[0, 1])
        score = corr * flush
        if flush >= 0.85 and corr >= 0.85 and (best is None or score > best[1]):
            best = (name, score)
    return best


def cursor_glyphs(frame: NDArray[np.generic], box: Box | tuple[int, int, int, int] | None = None) -> list[CursorMark]:
    """Small solid wedge glyphs (menu cursor arrows) inside ``box``. With ``box=None`` every framed box of
    the frame is searched (the whole frame when none is found)."""
    rgb = as_rgb(frame)
    fh, fw = rgb.shape[:2]
    if box is None:
        boxes = find_boxes(rgb)
        if boxes:
            found: list[CursorMark] = []
            for b in boxes:
                found.extend(cursor_glyphs(rgb, b))
            uniq: dict[tuple[int, int], CursorMark] = {}
            for m in sorted(found, key=lambda m: (m.y, m.x)):
                uniq.setdefault((m.x, m.y), m)
            return list(uniq.values())
        x0, y0, x1, y1 = 0, 0, fw, fh
    elif isinstance(box, Box):
        x0, y0, x1, y1 = box.inner_or_self()
    else:
        x0, y0, x1, y1 = box
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(fw, x1), min(fh, y1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return []
    sub = rgb[y0:y1, x0:x1]
    key = _color_key(sub)
    vals, counts = np.unique(key, return_counts=True)
    bg = int(vals[int(np.argmax(counts))])
    bg_rgb = _key_rgb(bg)
    dist = np.abs(sub.astype(np.int32) - bg_rgb[None, None, :]).max(axis=2)
    ink = dist >= 64
    scr_h = main_screen(rgb).shape[0] if not is_stacked(rgb) else rgb.shape[0] // 2
    min_h, max_h = max(4, int(0.03 * scr_h)), max(8, int(0.13 * scr_h))
    labels, n = ndimage.label(ink, structure=np.ones((3, 3), dtype=int))
    out: list[CursorMark] = []
    if n == 0:
        return out
    objects = ndimage.find_objects(labels)
    for i, sl in enumerate(objects, start=1):
        if sl is None:
            continue
        ys, xs = sl
        ch, cw = ys.stop - ys.start, xs.stop - xs.start
        if not (min_h <= ch <= max_h and 3 <= cw <= max_h + 2):
            continue
        comp = labels[sl] == i
        wedge = _wedge_orientation(comp)
        if wedge is None:
            continue
        # empty neighbours on the open side(s): one pixel of background left and right of the glyph
        pad = 1
        lx0, lx1 = max(0, xs.start - pad), min(ink.shape[1], xs.stop + pad)
        ring = ink[ys.start:ys.stop, lx0:xs.start]
        ring2 = ink[ys.start:ys.stop, xs.stop:lx1]
        if (ring.size and ring.any()) or (ring2.size and ring2.any()):
            continue
        out.append(CursorMark(x0 + (xs.start + xs.stop) // 2, y0 + (ys.start + ys.stop) // 2, cw, ch,
                              wedge[0], wedge[1]))
    out.sort(key=lambda m: (m.y, m.x))
    return out


def cursor_marks(frame: NDArray[np.generic], box: Box | tuple[int, int, int, int] | None = None) -> list[tuple[int, int]]:
    """Centres ``(x, y)`` of cursor-arrow candidates inside the menu ``box``: small solid triangular wedges
    whose left and right neighbours are empty. The selected menu item is the one on the cursor's row."""
    return [(m.x, m.y) for m in cursor_glyphs(frame, box)]


# ================================================================================================ HP bars
@dataclass(frozen=True)
class HPBar:
    """A detected HP gauge. ``fill`` in [0, 1]; ``color`` is ``green``/``yellow``/``red`` (from hue when the
    fill is coloured, from the fill fraction for monochrome fills: >1/2 green, >1/5 yellow, else red);
    ``monochrome`` tells which; ``box`` covers the whole gauge (filled and empty part)."""

    box: Box
    fill: float
    color: str
    monochrome: bool = False

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.box.as_tuple()


def _hsv(rgb: NDArray[np.int32]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    f = rgb.astype(np.float64) / 255.0
    mx, mn = f.max(axis=-1), f.min(axis=-1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-9), 0.0)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    hue = np.zeros_like(mx)
    nz = d > 1e-9
    rc = nz & (mx == r)
    gc = nz & (mx == g) & ~rc
    bc = nz & ~rc & ~gc
    hue[rc] = (60.0 * ((g - b)[rc] / d[rc])) % 360.0
    hue[gc] = 60.0 * ((b - r)[gc] / d[gc]) + 120.0
    hue[bc] = 60.0 * ((r - g)[bc] / d[bc]) + 240.0
    return hue, s, mx


def _hp_color_from_fraction(fill: float) -> str:
    return "green" if fill > 0.5 else ("yellow" if fill > 0.2 else "red")


def hp_bars(frame: NDArray[np.generic]) -> list[HPBar]:
    """Horizontal HP gauges: thin framed strips split into a filled and an empty part.

    Two detectors share the output:

    * *coloured fill*: a solid thin rectangle of saturated green/yellow/red (gen 2-5 and coloured gen 1)
      whose empty remainder (a uniform colour) continues to the right, with a uniform line above and below;
    * *monochrome fill*: a hollow thin rectangle drawn with the darkest tone (1-px frame, two interior rows,
      end caps) whose interior is dark on the left and light on the right (gen 1 on a GB palette).
    """
    found: list[HPBar] = []
    for y_off, scr in screens(frame):
        found.extend(_coloured_bars(scr, y_off))
        found.extend(_dark_bars(scr, y_off))
    found.sort(key=lambda b: (b.box.y0, b.box.x0))
    kept: list[HPBar] = []
    for bar in found:
        if all(_iou(bar.box, other.box) < 0.4 for other in kept):
            kept.append(bar)
    return kept


def _coloured_bars(rgb: Frame, y_off: int) -> list[HPBar]:
    h, w = rgb.shape[:2]
    key = _color_key(rgb)
    hue, sat, val = _hsv(rgb.astype(np.int32))
    fill_mask = (sat >= 0.4) & (val >= 0.4)
    classes = {
        "green": fill_mask & (hue >= 75) & (hue <= 170),
        "yellow": fill_mask & (hue >= 36) & (hue < 75),
        "red": fill_mask & ((hue <= 22) | (hue >= 335)),
    }
    min_total = max(12, int(0.12 * w))
    max_h = max(5, int(round(0.08 * h)))
    out: list[HPBar] = []
    for color, m in classes.items():
        labels, n = ndimage.label(m)
        if n == 0:
            continue
        for i, sl in enumerate(ndimage.find_objects(labels), start=1):
            if sl is None:
                continue
            ys, xs = sl
            bh, bw = ys.stop - ys.start, xs.stop - xs.start
            if not (2 <= bh <= max_h):
                continue
            comp = labels[sl] == i
            if comp.mean() < 0.85 or bw < 1:
                continue
            y0, y1, x0, x1 = ys.start, ys.stop, xs.start, xs.stop
            # empty part: per row, the colour right of the fill continues up to the frame cap
            ymid = (y0 + y1) // 2
            if x1 >= w:
                continue
            row_keys = key[y0:y1]
            empty_keys = [int(k) for k in row_keys[:, x1]]
            end = x1
            while end < w:
                col = row_keys[:, end]
                agree = float(np.mean([_key_dist(int(k), e) <= 24 for k, e in zip(col, empty_keys, strict=True)]))
                if agree >= 0.75:
                    end += 1
                else:
                    break
            if end - x1 >= 1 and _key_dist(empty_keys[len(empty_keys) // 2], int(key[ymid, x1 - 1])) < 16:
                continue
            # a short dark run is the end cap of a full gauge, not empty space
            if 0 < end - x1 <= 8:
                e_rgb = rgb[ymid, x1].astype(np.float64)
                lum_e = float((0.299 * e_rgb[0] + 0.587 * e_rgb[1] + 0.114 * e_rgb[2]) / 255.0)
                if lum_e < 0.2 or (end - x1 <= 4 and lum_e < 0.3) or (end - x1 <= 2 and lum_e < 0.45):
                    end = x1
            total_end = end
            total = total_end - x0
            fill_w = x1 - x0
            if total < min_total or total > 0.5 * w:
                continue
            if x0 <= 0 or total_end >= w - 1:  # a gauge is inset in its panel; scenery bands run off the screen
                continue
            # frame evidence: uniform lines above and below the strip
            score = 0.0
            ok_lines = 0
            for yy in (y0 - 1, y1):
                if 0 <= yy < h:
                    line = key[yy, x0:total_end]
                    vals, counts = np.unique(line, return_counts=True)
                    frac = float(counts.max()) / line.size
                    top = int(vals[int(np.argmax(counts))])
                    if frac >= 0.75 and _key_dist(top, int(key[ymid, x0])) >= 24:
                        ok_lines += 1
                        score += frac
            if ok_lines < 1:
                continue
            fraction = min(1.0, fill_w / float(max(total, 1)))
            box = Box(max(0, x0 - 1), max(0, y0 - 1) + y_off, min(w, total_end + 1), min(h, y1 + 1) + y_off,
                      score / 2.0, "light", (x0, y0 + y_off, total_end, y1 + y_off))
            out.append(HPBar(box, fraction, color, False))
    return out


def _dark_bars(rgb: Frame, y_off: int) -> list[HPBar]:
    """Monochrome gauges: dark 1-px frame lines above/below, dark end caps, interior dark-then-light."""
    h, w = rgb.shape[:2]
    ly = luma(rgb)
    lo, hi = float(ly.min()), float(ly.max())
    if hi - lo < 0.3:
        return []
    dark = ly < lo + 0.3 * (hi - lo)
    min_len = max(12, int(0.12 * w))
    max_len = int(0.5 * w)
    out: list[HPBar] = []
    # horizontal dark runs per row
    padded = np.pad(dark, ((0, 0), (1, 1)), constant_values=False)
    diff = np.diff(padded.astype(np.int8), axis=1)
    runs: dict[int, list[tuple[int, int]]] = {}
    ys, xs = np.nonzero(diff == 1)
    ye, xe = np.nonzero(diff == -1)
    for y, xa, xb in zip(ys, xs, xe, strict=False):
        if min_len <= xb - xa <= max_len:
            runs.setdefault(int(y), []).append((int(xa), int(xb)))
    del ye
    for y0, row_runs in sorted(runs.items()):
        for xa, xb in row_runs:
            for thick in range(3, 9):
                y1 = y0 + thick - 1
                if y1 >= h - 1 or y0 <= 0:
                    continue
                match = [r for r in runs.get(y1, []) if abs(r[0] - xa) <= 1 and abs(r[1] - xb) <= 1]
                if not match:
                    continue
                # isolated: no dark line right above the top line nor below the bottom line
                if dark[y0 - 1, xa:xb].mean() > 0.4 or dark[y1 + 1, xa:xb].mean() > 0.4:
                    continue
                rows_fill: list[float] = []
                good = True
                width = xb - xa
                for yy in range(y0 + 1, y1):
                    row = dark[yy]
                    left_cap = row[max(0, xa - 2):xa + 2]
                    right_cap = row[max(0, xb - 2):min(len(row), xb + 3)]
                    if not (left_cap.any() and right_cap.any()):
                        good = False
                        break
                    start = max(0, xa - 2) + int(np.argmax(left_cap))  # first dark pixel of the left cap
                    end = start
                    while end < len(row) and row[end]:
                        end += 1
                    if end >= xb - 2:  # dark all the way: full gauge (merged with the right cap)
                        rows_fill.append(1.0)
                        continue
                    if row[end:xb - 1].any():  # a dark pixel after the first light one (before the cap)
                        good = False
                        break
                    rows_fill.append(max(0.0, min(1.0, (end - xa - 1) / max(1, width - 2))))
                if not good or not rows_fill or max(rows_fill) - min(rows_fill) > 0.06:
                    continue
                fraction = float(np.median(rows_fill))
                box = Box(xa, y0 + y_off, xb, y1 + 1 + y_off, 0.8, "light", (xa + 1, y0 + 1 + y_off, xb - 1, y1 + y_off))
                out.append(HPBar(box, fraction, _hp_color_from_fraction(fraction), True))
                break
    return out


# ================================================================================================ signature
def _area_resize(a: Float, n: int) -> Float:
    h, w = a.shape
    ye = np.linspace(0, h, n + 1).astype(int)
    xe = np.linspace(0, w, n + 1).astype(int)
    rows = np.add.reduceat(a, ye[:-1], axis=0) / np.diff(ye)[:, None]
    out: Float = np.add.reduceat(rows, xe[:-1], axis=1) / np.diff(xe)[None, :]
    return out


def _run_profile(rgb: Frame, axis: int, bands: int = 8) -> Float:
    """Per band across the screen: fraction of pixels lying in a long (>= 12% of the side) run of one colour
    along ``axis`` (0: vertical runs, 1: horizontal runs): picks up frames, boxes, bars and flat panels."""
    arr = rgb.astype(np.int16)
    if axis == 0:
        arr = arr.transpose(1, 0, 2)
    h, w = arr.shape[:2]
    same = np.concatenate([np.zeros((h, 1), bool), np.abs(arr[:, 1:] - arr[:, :-1]).max(axis=2) <= 12], axis=1)
    min_len = max(6, int(0.12 * w))
    long_run = np.zeros((h, w), dtype=bool)
    for y in range(h):
        starts = np.flatnonzero(~same[y])
        ends = np.append(starts[1:], w)
        for a_, b_ in zip(starts, ends, strict=True):
            if b_ - a_ >= min_len:
                long_run[y, a_:b_] = True
    edges = np.linspace(0, h, bands + 1).astype(int)
    out = np.array([long_run[edges[i]:edges[i + 1]].mean() for i in range(bands)], dtype=np.float64)
    return out


def _signature_one(rgb: Frame) -> NDArray[np.float32]:
    ly = luma(rgb)
    thumb = _area_resize(ly, 16)
    sd = float(thumb.std())
    thumb_z = (thumb - thumb.mean()) / sd if sd > 1e-4 else np.zeros_like(thumb)
    gy, gx = np.gradient(ly)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi  # undirected orientation in [0, 1)
    bins = np.minimum((ang * _EDGE_BINS).astype(int), _EDGE_BINS - 1)
    h, w = ly.shape
    hist = np.zeros((4, 4, _EDGE_BINS), dtype=np.float64)
    ye = np.linspace(0, h, 5).astype(int)
    xe = np.linspace(0, w, 5).astype(int)
    density = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            m = mag[ye[i]:ye[i + 1], xe[j]:xe[j + 1]]
            b = bins[ye[i]:ye[i + 1], xe[j]:xe[j + 1]]
            hist[i, j] = np.bincount(b.ravel(), weights=m.ravel(), minlength=_EDGE_BINS)
            density[i, j] = float((m > 0.05).mean())
    hist_flat = hist.reshape(16, _EDGE_BINS)
    norm = np.linalg.norm(hist_flat, axis=1, keepdims=True)
    hist_flat = np.divide(hist_flat, norm, out=np.zeros_like(hist_flat), where=norm > 1e-9)
    runs = np.concatenate([_run_profile(rgb, 1), _run_profile(rgb, 0)])

    def unit(v: Float) -> Float:
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-9 else v

    parts = [unit(thumb_z.ravel()), unit(hist_flat.ravel()), unit(density.ravel()), unit(runs)]
    sig = np.concatenate(parts) / np.sqrt(len(parts))
    out: NDArray[np.float32] = sig.astype(np.float32)
    return out


def frame_signature(frame: NDArray[np.generic]) -> NDArray[np.float32]:
    """Small palette-robust embedding of a screen (``SIGNATURE_DIM`` = 416 floats per screen, unit norm
    per screen): the z-scored 16x16 luma thumbnail, a 4x4-cell histogram of edge orientations, the edge
    density per cell and the per-band share of long single-colour runs (panels, frames, bars), each block
    L2-normalised. Two screens of the same kind (overworld, battle, menu,
    dialog) are close in Euclidean distance whatever the palette; a stacked NDS frame returns both screens
    concatenated (832 floats)."""
    return np.concatenate([_signature_one(s) for _, s in screens(frame)])
