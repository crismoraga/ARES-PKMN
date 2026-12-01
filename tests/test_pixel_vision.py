"""Tests of ``ares_u.pixel.vision``: synthetic frames (always run) and clip-based accuracy checks.

The clips (``artifacts/pixel/clips/*.npz``) are recorded with ``scripts/pixel_make_clips.py`` from real
emulator runs (GB, GBC, GBA, NDS); the clip tests skip when they are missing. Run:

    .venv/Scripts/python.exe -m pytest -q -p no:pytestqt tests/test_pixel_vision.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from ares_u.pixel import vision as V

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

SIZES = {"gb": (144, 160), "gba": (160, 240), "nds": (192, 256)}
PALETTE = np.array([[255, 239, 255], [173, 206, 239], [115, 156, 206], [165, 214, 132], [74, 165, 90], [24, 16, 16]],
                   dtype=np.uint8)


def world(h: int, w: int, seed: int = 0) -> np.ndarray:
    """A large random tile map (8-px tiles, 6-colour palette) with some structure, bigger than the screen."""
    rng = np.random.default_rng(seed)
    tiles = rng.integers(0, len(PALETTE), size=(h // 8 + 12, w // 8 + 12))
    img = PALETTE[np.kron(tiles, np.ones((8, 8), dtype=int))]
    # within-tile detail so that 1-px shifts are distinguishable
    detail = rng.random(img.shape[:2]) < 0.15
    img[detail] = PALETTE[rng.integers(0, len(PALETTE), size=int(detail.sum()))]
    return img.astype(np.uint8)


def view(big: np.ndarray, h: int, w: int, ox: int, oy: int, sprite: int = 0) -> np.ndarray:
    """Camera window at (ox, oy) with the player sprite drawn at the centre."""
    f = big[oy:oy + h, ox:ox + w].copy()
    cy, cx = h // 2, w // 2
    f[cy - 8:cy + 8, cx - 8:cx + 8] = (200, 40, 40)
    f[cy - 8 + (sprite % 2) * 3:cy - 2 + (sprite % 2) * 3, cx - 4:cx + 4] = (250, 250, 250)
    return f


@pytest.mark.parametrize("console", sorted(SIZES))
@pytest.mark.parametrize("dx,dy", [(16, 0), (-16, 0), (0, 16), (0, -16), (8, 0), (0, -5)])
def test_scroll_shift_recovers_displacement(console: str, dx: int, dy: int) -> None:
    h, w = SIZES[console]
    big = world(h, w, seed=3)
    a = view(big, h, w, 40, 40)
    b = view(big, h, w, 40 + dx, 40 + dy, sprite=1)  # camera moves (dx, dy): content slides by (-dx, -dy)
    sx, sy, conf = V.scroll_shift(a, b)
    assert (sx, sy) == (-dx, -dy)
    assert conf > 0.5


@pytest.mark.parametrize("console", sorted(SIZES))
def test_bump_and_idle_report_zero_shift(console: str) -> None:
    h, w = SIZES[console]
    big = world(h, w, seed=4)
    a, b = view(big, h, w, 40, 40, sprite=0), view(big, h, w, 40, 40, sprite=1)  # only the sprite animates
    assert V.scroll_shift(a, b)[:2] == (0, 0)
    assert V.scroll_shift(a, b)[2] > 0.9
    motion = V.estimate_motion(a, b)
    assert motion.kind == "animated" and (motion.dx, motion.dy) == (0, 0)
    assert V.estimate_motion(a, a.copy()).kind == "still"


def test_scroll_with_moving_npc_and_static_overlay() -> None:
    h, w = SIZES["gba"]
    big = world(h, w, seed=5)
    a, b = view(big, h, w, 40, 40), view(big, h, w, 56, 40, sprite=1)
    for f, off in ((a, 0), (b, 6)):  # an NPC walking by 6 px and a fixed overlay band at the bottom
        f[20:36, 150 + off:166 + off] = (0, 0, 255)
        stripes = np.where((np.arange(24)[:, None] // 2) % 2 == 0, 250, 10).astype(np.uint8)
        f[h - 24:, :] = stripes[:, :, None].repeat(w, axis=1).repeat(3, axis=2)
    assert V.scroll_shift(a, b)[:2] == (-16, 0)


def test_blank_and_unrelated_frames_have_no_confident_shift() -> None:
    h, w = SIZES["gb"]
    blank = np.full((h, w, 3), 255, np.uint8)
    assert V.scroll_shift(blank, blank)[2] <= 0.0 + 1.0  # defined, never raises
    a, b = view(world(h, w, 1), h, w, 40, 40), view(world(h, w, 2), h, w, 40, 40)
    assert V.scroll_shift(a, b)[2] < 0.3


def test_transition_kinds() -> None:
    h, w = SIZES["gb"]
    big = world(h, w, 7)
    a = view(big, h, w, 40, 40)
    black, white = np.zeros_like(a), np.full_like(a, 255)
    assert V.transition_kind(a, a.copy()) == "none"
    assert V.transition_kind(a, view(big, h, w, 56, 40)) == "none"  # a scroll is not a transition
    assert V.transition_kind(a, black) == "fade_black"
    assert V.transition_kind(black, a) == "fade_black"
    assert V.transition_kind(a, white) == "fade_white"
    assert V.transition_kind(white, a) == "fade_white"
    faded = (a.astype(float) * 0.25).astype(np.uint8)  # mid fade to black: darker, contrast collapsed
    assert V.transition_kind(a, faded) == "fade_black"
    washed = (255 - (255 - a.astype(float)) * 0.25).astype(np.uint8)
    assert V.transition_kind(a, washed) == "fade_white"
    other = view(world(h, w, 8), h, w, 40, 40)
    assert V.transition_kind(a, other) == "cut"
    assert V.estimate_motion(a, black).kind == "transition"


def dialog_frame(h: int, w: int, light: bool = True, text: int = 0, arrow: bool = False, seed: int = 0) -> np.ndarray:
    big = world(h, w, seed)
    f = big[:h, :w].copy()
    fill, ink, edge = ((250, 250, 250), (20, 20, 20), (30, 30, 90)) if light else ((30, 60, 90), (240, 240, 240), (230, 200, 90))
    y0, y1, x0, x1 = int(h * 0.68), h - 2, 2, w - 2
    f[y0:y1, x0:x1] = edge
    f[y0 + 3:y1 - 3, x0 + 3:x1 - 3] = fill
    rng = np.random.default_rng(10 + text)
    for line in range(2):
        y = y0 + 8 + line * 14
        for k in range(text):
            xx = x0 + 10 + k * 7
            f[y:y + 7, xx:xx + 5][rng.random((7, 5)) < 0.5] = ink
    if arrow:
        f[y1 - 12:y1 - 7, x1 - 14:x1 - 8] = ink
    return f


@pytest.mark.parametrize("console", sorted(SIZES))
@pytest.mark.parametrize("light", [True, False])
def test_text_box_found_and_located(console: str, light: bool) -> None:
    h, w = SIZES[console]
    frame = dialog_frame(h, w, light=light, text=12)
    box = V.text_box(frame)
    assert box is not None
    assert box.y0 > h * 0.55 and box.width > 0.9 * w and box.polarity == ("light" if light else "dark")
    assert V.text_box(view(world(h, w, 1), h, w, 40, 40)) is None


def test_text_box_changed_semantics() -> None:
    h, w = SIZES["gba"]
    a = dialog_frame(h, w, text=8)
    assert not V.text_box_changed(a, a.copy())
    assert V.text_box_changed(a, dialog_frame(h, w, text=9))  # a character was typed
    assert not V.text_box_changed(dialog_frame(h, w, text=10), dialog_frame(h, w, text=10, arrow=True))  # arrow blink
    assert V.text_box_changed(a, view(world(h, w, 1), h, w, 40, 40))  # box closed
    assert V.text_box_changed(view(world(h, w, 1), h, w, 40, 40), a)  # box opened


def stacked(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    return np.concatenate([top, bottom], axis=0)


def test_stacked_nds_frame_uses_both_screens() -> None:
    h, w = SIZES["nds"]
    top = view(world(h, w, 1), h, w, 40, 40)
    bottom = dialog_frame(h, w, text=10, seed=2)
    box = V.text_box(stacked(top, bottom))
    assert box is not None and box.y0 > h  # found on the bottom screen, in stacked coordinates
    a = stacked(top, bottom)
    b = stacked(view(world(h, w, 1), h, w, 40, 56), bottom)
    assert V.scroll_shift(a, b)[:2] == (0, -16)  # scroll is measured on the top screen only


def hp_frame(h: int, w: int, fill: float, mode: str, x0: int = 20, y0: int = 20, length: int = 64) -> np.ndarray:
    """A panel with an HP gauge. mode: 'colour' (green/yellow/red fill, grey empty part), 'mono' (dark fill
    on light, 1-px dark frame and end caps)."""
    f = np.full((h, w, 3), 245, np.uint8)
    thick = 2 if mode == "mono" else 3
    dark = np.array((24, 16, 16), np.uint8)
    f[y0:y0 + thick + 2, x0:x0 + length + 2] = dark  # frame block
    inner = np.s_[y0 + 1:y0 + 1 + thick, x0 + 1:x0 + 1 + length]
    f[inner] = (245, 245, 245) if mode == "mono" else (90, 90, 90)
    n = int(round(fill * length))
    color = (24, 16, 16) if mode == "mono" else ((70, 200, 90) if fill > 0.5 else ((240, 200, 40) if fill > 0.2 else (230, 50, 40)))
    f[y0 + 1:y0 + 1 + thick, x0 + 1:x0 + 1 + n] = color
    return f


@pytest.mark.parametrize("console", sorted(SIZES))
@pytest.mark.parametrize("fill,color", [(1.0, "green"), (0.75, "green"), (0.5, "yellow"), (0.3, "yellow"), (0.1, "red")])
def test_hp_bar_coloured(console: str, fill: float, color: str) -> None:
    h, w = SIZES[console]
    bars = V.hp_bars(hp_frame(h, w, fill, "colour"))
    assert len(bars) == 1
    assert abs(bars[0].fill - fill) <= 0.03 and not bars[0].monochrome
    expected = "green" if fill > 0.5 else ("yellow" if fill > 0.2 else "red")
    assert bars[0].color == expected
    assert abs(bars[0].box.width - 66) <= 4 and bars[0].box.height <= 8


@pytest.mark.parametrize("fill", [1.0, 0.8, 0.5, 0.25, 0.05])
def test_hp_bar_monochrome_dark_on_light(fill: float) -> None:
    h, w = SIZES["gb"]
    bars = V.hp_bars(hp_frame(h, w, fill, "mono"))
    assert len(bars) == 1 and bars[0].monochrome
    assert abs(bars[0].fill - fill) <= 0.04
    assert bars[0].color == ("green" if fill > 0.5 else ("yellow" if fill > 0.2 else "red"))


def test_hp_bar_two_bars_and_no_bars() -> None:
    h, w = SIZES["gba"]
    f = hp_frame(h, w, 0.6, "colour", 30, 30)
    g = hp_frame(h, w, 0.15, "colour", 150, 100)
    f[100:106, 150:218] = g[100:106, 150:218]
    f[98:104, 148:220] = g[98:104, 148:220]
    bars = V.hp_bars(np.where(g == 245, f, g).astype(np.uint8))
    assert [round(b.fill, 1) for b in bars] == [0.6, 0.1] or [round(b.fill, 1) for b in bars] == [0.6, 0.2]
    assert V.hp_bars(view(world(h, w, 1), h, w, 10, 10)) == []


def menu_frame(h: int, w: int, item: int, items: int = 4, shape: str = "right", seed: int = 0) -> np.ndarray:
    f = world(h, w, seed)[:h, :w].copy()
    x0, y0, x1, y1 = int(w * 0.5), 4, w - 4, 4 + items * 16 + 8
    f[y0:y1, x0:x1] = (30, 30, 30)
    f[y0 + 2:y1 - 2, x0 + 2:x1 - 2] = (250, 250, 250)
    rng = np.random.default_rng(1)
    for k in range(items):
        y = y0 + 8 + k * 16
        for c in range(6):
            f[y:y + 7, x0 + 18 + c * 8:x0 + 18 + c * 8 + 5][rng.random((7, 5)) < 0.55] = (20, 20, 20)
    y = y0 + 8 + item * 16
    tri = np.zeros((9, 5), bool)
    for r in range(9):
        tri[r, :5 - abs(r - 4)] = True
    if shape == "down":
        tri = tri.T
    f[y - 1:y - 1 + tri.shape[0], x0 + 6:x0 + 6 + tri.shape[1]][tri] = (20, 20, 20)
    return f


@pytest.mark.parametrize("console", sorted(SIZES))
@pytest.mark.parametrize("item", [0, 1, 3])
def test_cursor_marks_follow_selected_item(console: str, item: int) -> None:
    h, w = SIZES[console]
    frame = menu_frame(h, w, item)
    box = max(V.find_boxes(frame), key=lambda b: b.area)
    marks = V.cursor_marks(frame, box)
    assert len(marks) == 1
    assert abs(marks[0][1] - (4 + 8 + item * 16 + 3)) <= 2
    assert len(V.cursor_marks(frame)) == 1  # box found automatically


def test_cursor_marks_ignore_text() -> None:
    h, w = SIZES["gb"]
    f = menu_frame(h, w, 0)
    f[4 + 8 - 1:4 + 8 + 9, 84:93] = (250, 250, 250)  # erase the cursor
    box = max(V.find_boxes(f), key=lambda b: b.area)
    assert V.cursor_marks(f, box) == []


def test_frame_signature_properties() -> None:
    h, w = SIZES["gb"]
    a = view(world(h, w, 1), h, w, 40, 40)
    sig = V.frame_signature(a)
    assert sig.shape == (V.SIGNATURE_DIM,) and sig.dtype == np.float32 and np.isfinite(sig).all()
    assert np.allclose(sig, V.frame_signature(a.copy()))
    perm = np.array([3, 0, 5, 1, 4, 2])
    # a monotone re-colouring (another palette) keeps the signature close
    lum = (0.299 * PALETTE[:, 0] + 0.587 * PALETTE[:, 1] + 0.114 * PALETTE[:, 2])
    order = np.argsort(lum)
    remap = np.zeros((256, 256, 256), dtype=np.uint8)
    del perm, remap, order
    shifted = np.clip(a.astype(int) * 0.6 + 40, 0, 255).astype(np.uint8)  # brighter/lower-contrast palette
    d_same = float(np.linalg.norm(sig - V.frame_signature(shifted)))
    other = V.frame_signature(dialog_frame(h, w, text=12))
    d_other = float(np.linalg.norm(sig - other))
    assert d_same < d_other
    assert V.frame_signature(np.concatenate([a, a], axis=0)).shape == (2 * V.SIGNATURE_DIM,)


def test_input_validation() -> None:
    with pytest.raises(ValueError):
        V.as_rgb(np.zeros((4, 4, 2), np.uint8))
    g = np.full((144, 160), 128, np.uint8)  # grey frames are accepted
    assert V.text_box(g) is None and V.hp_bars(g) == []
    assert V.step_px(np.zeros((144, 160, 3), np.uint8)) == 16


# ================================================================================ real clips
def _eval():  # type: ignore[no-untyped-def]
    import pixel_eval_clips as ev

    if not ev.available():
        pytest.skip("artifacts/pixel/clips missing: run scripts/pixel_make_clips.py <game>")
    return ev


GBS = ("rojo",)
GBCS = ("cristal",)
GBAS = ("firered", "emerald")
NDSS = ("platino", "heartgold", "negro", "negro2")
ALL = {"gb": GBS, "gbc": GBCS, "gba": GBAS, "nds": NDSS}


@pytest.mark.parametrize("console", sorted(ALL))
def test_clips_scroll_zero_and_kind(console: str) -> None:
    ev = _eval()
    out = ev.eval_motion(ALL[console])
    if not out["shift"].n:
        pytest.skip(f"no walk clips for {console}")
    floor = {"gb": 0.95, "gbc": 0.9, "gba": 0.9, "nds": 0.75}[console]
    assert out["shift"].rate >= floor, (console, out["shift"])
    assert out["zero"].rate >= 0.9, (console, out["zero"])
    if out["shift_conf"].n:
        assert out["shift_conf"].rate >= floor, (console, out["shift_conf"])


@pytest.mark.parametrize("console", sorted(ALL))
def test_clips_transitions(console: str) -> None:
    ev = _eval()
    out = ev.eval_transitions(ALL[console])
    assert out["false_pos"].n == 0 or out["false_pos"].rate >= 0.9, (console, out["false_pos"])
    for key in ("map_change", "battle_start"):
        if out[key].n:
            assert out[key].rate >= 0.5, (console, key, out[key])


@pytest.mark.parametrize("console", sorted(ALL))
def test_clips_text_box(console: str) -> None:
    ev = _eval()
    out = ev.eval_text_box(ALL[console])
    if out["present"].n:
        assert out["present"].rate >= 0.75, (console, out["present"])
    if out["absent"].n:
        assert out["absent"].rate >= 0.9, (console, out["absent"])
    if out["advance"].n:
        assert out["advance"].rate >= 0.5 and out["static"].rate == 1.0, (console, out)


@pytest.mark.parametrize("console", ["gb", "gbc", "gba"])
def test_clips_cursor(console: str) -> None:
    ev = _eval()
    out = ev.eval_cursor(ALL[console])
    if not out["single"].n:
        pytest.skip("no menu clips")
    assert out["single"].rate >= 0.9 and out["moves"].rate >= 0.9, (console, out)


@pytest.mark.parametrize("console", sorted(ALL))
def test_clips_hp_bars(console: str) -> None:
    ev = _eval()
    out = ev.eval_hp(ALL[console])
    if not out["fill"].n:
        pytest.skip("no battle clips")
    assert out["fill"].rate >= 0.9, (console, out["fill"])
    assert out["monotone"].rate >= 0.95, (console, out["monotone"])
    if out["color"].n:
        assert out["color"].rate >= 0.9, (console, out["color"])


@pytest.mark.parametrize("console", sorted(ALL))
def test_clips_signature_clusters_screen_types(console: str) -> None:
    ev = _eval()
    res = ev.eval_signature(ALL[console])
    if res.n < 10:
        pytest.skip("not enough labelled screens")
    assert res.rate >= 0.7, (console, res)
