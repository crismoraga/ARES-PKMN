"""Tests of ``ares_u.pixel.agent`` / ``ares_u.pixel.tasks``: synthetic frames (always run) and one emulator smoke test.

    .venv/Scripts/python.exe -m pytest -q -p no:pytestqt tests/test_pixel_agent.py
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from ares_u.gal.games import GAMES
from ares_u.pixel import agent as agent_mod
from ares_u.pixel import vision as V
from ares_u.pixel.agent import CORE, DIRS, TOUCH_PREFIX, PixelAgent, perceive, touch_arms
from ares_u.pixel.kb import KnowledgeBase
from ares_u.pixel.tasks import AgentView
from tests.test_pixel_vision import SIZES, dialog_frame, hp_frame, menu_frame, view, world

H, W = SIZES["gb"]
Frame = NDArray[np.uint8]


def two_bar_frame(h: int, w: int) -> Frame:
    f = hp_frame(h, w, 0.6, "colour", 30, 30)
    g = hp_frame(h, w, 0.15, "colour", 150, 100)
    f[100:106, 150:218] = g[100:106, 150:218]
    f[98:104, 148:220] = g[98:104, 148:220]
    return np.where(g == 245, f, g).astype(np.uint8)


# ------------------------------------------------------------------------------------------- fake view
class FakeView:
    """A tiny scripted world: ``step_fn(state, button) -> state`` and ``frame_fn(state) -> frame``."""

    buttons = ("A", "B", "START", "SELECT", "UP", "DOWN", "LEFT", "RIGHT", "L", "R")

    def __init__(self, state: Any, step_fn: Any, frame_fn: Any) -> None:
        self.state, self.step_fn, self.frame_fn = state, step_fn, frame_fn
        self._frames = 0
        self.presses: list[str] = []

    @property
    def frames(self) -> int:
        return self._frames

    def observe(self) -> Frame:
        out: Frame = self.frame_fn(self.state)
        return out

    def press(self, buttons: frozenset[str], hold: int = 8, release: int = 8) -> None:
        (b,) = tuple(buttons)
        self.presses.append(b)
        self.state = self.step_fn(self.state, b)
        self._frames += hold + release

    def wait(self, frames: int) -> None:
        self._frames += frames


def text_world() -> FakeView:
    """A dialog: only A advances it (the text length cycles through 6..12)."""
    lengths = [k for k in range(4, 20) if perceive(dialog_frame(H, W, text=k, seed=1)).raw == "text"][:6]
    assert len(lengths) >= 4
    return FakeView(0, lambda s, b: (s + 1) % len(lengths) if b == "A" else s,
                    lambda s: dialog_frame(H, W, text=lengths[s], arrow=False, seed=1))


def walk_world() -> FakeView:
    """An open field: directions scroll the camera by one tile (16 px), other buttons do nothing."""
    big = world(H, W, seed=11)
    d = {"UP": (0, -16), "DOWN": (0, 16), "LEFT": (-16, 0), "RIGHT": (16, 0)}

    def step(s: tuple[int, int, int], b: str) -> tuple[int, int, int]:
        if b not in d:
            return s
        return (min(max(s[0] + d[b][0], 8), 8 + 16 * 5), min(max(s[1] + d[b][1], 8), 8 + 16 * 5), s[2] + 1)

    return FakeView((40, 40, 0), step, lambda s: view(big, H, W, s[0], s[1], sprite=s[2]))


# ------------------------------------------------------------------------------------------- context
def test_context_classification() -> None:
    assert perceive(dialog_frame(H, W, text=8)).raw == "text"
    assert perceive(menu_frame(H, W, 1)).raw == "menu"
    assert perceive(view(world(H, W, 2), H, W, 40, 40)).raw == "field"
    assert perceive(np.zeros((H, W, 3), np.uint8)).raw == "blank"
    assert perceive(np.full((H, W, 3), 255, np.uint8)).raw == "blank"
    gh, gw = SIZES["gba"]
    assert perceive(two_bar_frame(gh, gw)).raw == "battle"
    f = two_bar_frame(gh, gw)
    m = menu_frame(gh, gw, 0)
    f[:80, 118:] = m[:80, 118:]
    assert perceive(f).raw == "battle_menu"


def test_striped_floor_is_not_a_battle() -> None:
    f = np.full((H, W, 3), 255, np.uint8)
    for k in range(10):  # touching yellow planks, like a wooden floor
        f[30 + 4 * k:34 + 4 * k, 15:80] = (240, 200, 40) if k % 2 == 0 else (230, 195, 50)
    assert perceive(f).raw != "battle"


# ------------------------------------------------------------------------------------------- labelling
def label(ctx: str, button: str, a: Frame, b: Frame) -> str:
    ag = PixelAgent(KnowledgeBase.empty(), "gb", 0)
    return ag._label(ctx, button, perceive(a), perceive(b), a, b)


def test_outcome_labels() -> None:
    big = world(H, W, seed=4)
    a, moved, bump = view(big, H, W, 40, 40), view(big, H, W, 56, 40, sprite=1), view(big, H, W, 40, 40, sprite=1)
    assert label("field", "RIGHT", a, moved) == "moved"
    assert label("field", "RIGHT", a, bump) == "blocked"
    assert label("field", "A", a, a.copy()) == "nothing"
    assert label("scene", "RIGHT", a, a.copy()) == "nothing"
    assert label("text", "A", dialog_frame(H, W, text=8), dialog_frame(H, W, text=12)) == "text_advanced"
    assert label("field", "A", a, dialog_frame(H, W, text=8)) == "text_advanced"
    assert label("text", "B", dialog_frame(H, W, text=8), dialog_frame(H, W, text=8)) == "nothing"
    assert label("field", "START", a, menu_frame(H, W, 0)) == "menu_opened"
    assert label("menu", "B", menu_frame(H, W, 0), a) == "menu_closed"
    assert label("menu", "DOWN", menu_frame(H, W, 0), menu_frame(H, W, 1)) == "cursor_moved"
    assert label("field", "A", a, np.zeros((H, W, 3), np.uint8)) == "screen_changed"
    assert label("scene", "START", a, view(world(H, W, 9), H, W, 40, 40)) == "screen_changed"


# ------------------------------------------------------------------------------------------- behaviour
def run(agent: PixelAgent, fv: FakeView, n: int) -> list[tuple[str, str, str]]:
    out = []
    for _ in range(n):
        r = agent.step(fv)
        out.append((r.context, r.button, r.outcome))
    return out


def test_determinism_given_seed() -> None:
    a = run(PixelAgent(KnowledgeBase.empty(), "gb", 5), walk_world(), 25)
    b = run(PixelAgent(KnowledgeBase.empty(), "gb", 5), walk_world(), 25)
    c = run(PixelAgent(KnowledgeBase.empty(), "gb", 6), walk_world(), 25)
    assert a == b
    assert a != c


def test_learns_which_button_advances_text() -> None:
    kb = KnowledgeBase.empty()
    ag = PixelAgent(kb, "gb", 0)
    fv = text_world()
    run(ag, fv, 45)
    kb = ag.kb  # the KB the episode hands on: input + evidence, keyed by console family
    assert kb.button_for("gb|text", "text_advanced", list(CORE)) == "A"
    assert kb.buttons["gb|text"]["A"].prob("text_advanced") > 0.8
    for b in DIRS:  # directions were tried and found useless in this context
        assert kb.buttons["gb|text"][b].c.get("nothing", 0) >= 1
    # exploitation: with what it learned the agent picks A, and drops the useless buttons
    picks = [ag._ucb_pick("text", list(CORE), goal=("text_advanced",)) for _ in range(20)]
    assert picks.count("A") == 20
    # a fresh agent with the learned KB (frozen copy) presses A most of the time on a new dialog
    fresh = PixelAgent(kb, "gb", 1, learn=False)
    fv2 = text_world()
    presses = [t[1] for t in run(fresh, fv2, 25)]
    assert presses.count("A") >= 15


def test_imported_knowledge_is_a_bounded_prior() -> None:
    """Thousands of imported trials shrink to a few pseudo-trials (more when learned on the same console family),
    so the current game's evidence takes over quickly."""
    from ares_u.pixel.agent import PRIOR_N_CROSS, PRIOR_N_SAME, tempered_prior

    kb = KnowledgeBase.empty()
    for _ in range(3000):
        kb.record_button("nds|text", "B", "nothing")
        kb.record_button("gb|text", "A", "text_advanced")
        kb.record_value("gb|text", "A", 1.0)
    work = tempered_prior(kb, "gb")
    assert abs(work.buttons["text"]["A"].total - PRIOR_N_SAME) < 1e-9
    assert abs(work.buttons["text"]["B"].total - PRIOR_N_CROSS) < 1e-9
    assert work.values["text"]["A"].n == int(PRIOR_N_SAME) and work.values["text"]["A"].mean == 1.0
    ag = PixelAgent(kb, "gb", 0)
    assert ag.kb.sha256() == kb.merge(KnowledgeBase.empty()).sha256()  # nothing learned yet: input unchanged


def test_frozen_kb_is_not_modified() -> None:
    kb = KnowledgeBase.empty()
    kb.record_button("text", "A", "text_advanced")
    sha = kb.sha256()
    run(PixelAgent(kb, "gb", 0, learn=False), text_world(), 6)
    assert kb.sha256() == sha


def test_field_exploration_dead_reckons_and_learns_tile_size() -> None:
    kb = KnowledgeBase.empty()
    ag = PixelAgent(kb, "gb", 3)
    recs = run(ag, walk_world(), 40)
    assert any(o == "moved" for _, _, o in recs)
    assert ag.kb.tile_px("gb") == 16
    assert any(c == "field" for c, _, _ in recs)  # scrolling promoted the context from scene to field
    assert len(ag._visits) >= 4


# ------------------------------------------------------------------------------------------- touch
class TouchFakeView(FakeView):
    """Buttons do nothing; a tap at a point inside the lower-right half flips the scene (state 0 <-> 1)."""

    can_touch = True

    def __init__(self) -> None:
        super().__init__(0, lambda s, b: s, lambda s: view(world(H, W, seed=20 + s), H, W, 40, 40))
        self.taps: list[tuple[int, int]] = []

    def touch(self, x: int, y: int, hold: int = 8, release: int = 8) -> None:
        self.taps.append((x, y))
        if x >= W // 3 and y >= H // 3:
            self.state = 1 - self.state
        self._frames += hold + release


def stacked_frame() -> Frame:
    top = np.zeros((192, 256, 3), np.uint8) + 90
    bottom = dialog_frame(192, 256, text=8, seed=2)
    return np.concatenate([top, bottom], axis=0)


def test_touch_arms_are_location_keys_on_the_bottom_screen() -> None:
    arms = touch_arms(stacked_frame())
    names = [f"{TOUCH_PREFIX}r{r}c{c}" for r in range(3) for c in range(3)]
    assert arms and set(arms) < set(names)  # a framed box on the touch screen: only its cell is offered
    assert all(0 <= x < 256 and 0 <= y < 192 for x, y in arms.values())
    bx = V.find_boxes(stacked_frame())
    assert any(abs(arms[k][0] - b.center[0]) <= 1 and abs(arms[k][1] - (b.center[1] - 192)) <= 1
               for k in arms for b in bx)  # tapped at the box centre, in touch-screen coordinates
    plain = touch_arms(np.full((192, 256, 3), 90, np.uint8))  # nothing to see: pure 3x3 grid
    assert list(plain) == names
    assert plain["touch:r0c0"] == (42, 32) and plain["touch:r2c2"] == (213, 160)
    assert touch_arms(stacked_frame()) == arms  # deterministic


def test_agent_without_touch_never_touches() -> None:
    fv = walk_world()
    recs = run(PixelAgent(KnowledgeBase.empty(), "gb", 0), fv, 30)
    assert all(not b.startswith(TOUCH_PREFIX) for _, b, _ in recs)


def test_touch_agent_discovers_touch_when_buttons_do_nothing() -> None:
    kb = KnowledgeBase.empty()
    fv = TouchFakeView()
    ag = PixelAgent(kb, "nds", 0)
    recs = run(ag, fv, 60)
    kb = ag.kb
    assert fv.taps, "the agent never tried the touch screen"
    touched = [(b, o) for _, b, o in recs if b.startswith(TOUCH_PREFIX)]
    assert any(o == "screen_changed" for _, o in touched)
    assert all(not b.startswith(TOUCH_PREFIX) or b in kb.buttons["nds|" + c] for c, b, _ in recs)
    assert any(a.startswith(TOUCH_PREFIX) for a in kb.buttons["nds|scene"])
    assert any(a.startswith(TOUCH_PREFIX) for a in kb.values["nds|scene"])
    assert all(0 <= x < W and 0 <= y < H for x, y in fv.taps)


def test_touch_agent_is_deterministic() -> None:
    a = run(PixelAgent(KnowledgeBase.empty(), "nds", 5), TouchFakeView(), 40)
    b = run(PixelAgent(KnowledgeBase.empty(), "nds", 5), TouchFakeView(), 40)
    c = run(PixelAgent(KnowledgeBase.empty(), "nds", 6), TouchFakeView(), 40)
    assert a == b
    assert a != c


# ------------------------------------------------------------------------------------------- isolation
def test_agent_view_exposes_only_screen_and_pad() -> None:
    env = SimpleNamespace(observe=lambda: np.zeros((H, W, 3), np.uint8), press=lambda *a: None, wait=lambda n: None,
                          frame_count=7, referee=object(), load_state=lambda s: None, _bridge=object())
    v = AgentView(env)  # type: ignore[arg-type]
    public = {n for n in dir(v) if not n.startswith("_")}
    assert public == {"observe", "press", "wait", "frames", "buttons", "can_touch"}
    assert v.can_touch is False and not hasattr(v, "touch")
    for forbidden in ("load_state", "save_state", "referee", "env", "_bridge", "_env", "log", "touch"):
        assert not hasattr(v, forbidden)
    assert v.frames == 7 and "A" in v.buttons and "START" in v.buttons
    assert not hasattr(v, "__dict__")


def test_agent_view_touch_only_on_touch_consoles() -> None:
    taps: list[tuple[int, ...]] = []
    base = dict(observe=lambda: np.zeros((H, W, 3), np.uint8), press=lambda *a: None, wait=lambda n: None,
                frame_count=3, referee=object(), load_state=lambda s: None, _bridge=object())
    gba = AgentView(SimpleNamespace(console="gba", touch=lambda *a: taps.append(a), **base))  # type: ignore[arg-type]
    assert gba.can_touch is False and not hasattr(gba, "touch")
    nds = AgentView(SimpleNamespace(console="nds", touch=lambda *a: taps.append(a), **base))  # type: ignore[arg-type]
    assert nds.can_touch is True
    tap: Any = nds.touch  # type: ignore[attr-defined]
    tap(10, 20)
    tap(1, 2, 3, 4)
    assert taps == [(10, 20, 8, 8), (1, 2, 3, 4)]
    public = {n for n in dir(nds) if not n.startswith("_")}
    assert public == {"observe", "press", "wait", "frames", "buttons", "can_touch", "touch"}
    for forbidden in ("load_state", "save_state", "referee", "env", "_bridge", "_env", "log"):
        assert not hasattr(nds, forbidden)


def test_agent_source_has_no_referee_and_no_game_constants() -> None:
    src = Path(agent_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            modules.append(base)
            modules += [f"{base}.{a.name}" for a in node.names]
    for m in modules:
        for banned in ("referee", "record", "core", "ares_u.universal", "tasks", "env", "gal"):
            assert not re.search(rf"(^|\.){re.escape(banned)}(\.|$)", m), f"agent.py imports {m}"
    low = src.lower()
    for key, spec in GAMES.items():
        assert not re.search(rf"\b{re.escape(key)}\b", low), f"game key {key!r} in agent.py"
        assert spec.title.lower() not in low
    assert not re.search(r"0x[0-9a-f]{4,}", low)  # no RAM addresses
    assert not re.search(r"pok[eé]mon|pikachu|oak\b|pallet", low.replace("pokemon-agnostic", ""))


# ------------------------------------------------------------------------------------------- emulator
@pytest.mark.native
def test_smoke_rojo_small_budget() -> None:
    from ares_u.gal.games import game
    from ares_u.pixel.tasks import run_t1

    if not game("rojo").rom.exists():
        pytest.skip("ROM missing")
    kb = KnowledgeBase.empty()
    res = run_t1("rojo", kb, 0, 2500)
    assert res["frames_used"] >= 2000 and res["steps"] > 20
    assert res["kb_in_sha"] != res["kb_out_sha"]
    assert res["manifest"]["game"] == "rojo" and res["manifest"]["seed"] == 0
    assert res["button_log_len"] == res["steps"] and res["kb"] is kb
    assert sum(sum(c.values()) for c in res["outcome_counts"].values()) == res["steps"]
