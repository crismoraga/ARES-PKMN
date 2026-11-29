"""Pixels-in, buttons-out environment: the only interface the game-agnostic pixel agent may use.

``PixelEnv`` wraps the emulator bridges of :mod:`ares_u.gal` (mGBA multi-core for GB/GBC/GBA,
DeSmuME or melonDS for NDS) behind what a human has: a screen and a pad.

* observation: ``observe() -> uint8[H, W, 3]`` RGB. NDS: top and bottom screens stacked vertically
  (``screens`` gives each screen's row range).
* action: ``press(buttons, hold, release)``, ``wait(frames)`` (and ``touch`` on NDS, the touch screen
  being part of the console's own interface).
* nothing else. RAM is never reachable from the public surface of this class: the emulator bridge
  lives in ``self._bridge`` and **agent code must never touch it**. The referee (scoring only) obtains
  it through :func:`referee_handle`, which is deliberately not re-exported by ``ares_u.pixel``.

Replicability. A run is fully defined by ``(ROM sha256, start, seed, agent version)``. The start is
either ``power_on()`` (fresh boot: no save file, no savestate) or a state obtained by replaying a
recorded log from power-on. Every ``press``/``touch``/``wait`` is appended to ``env.log`` as a compact
tuple, so :meth:`PixelEnv.replay` rebuilds the exact frames. ``load_state`` is logged too, but a log
containing it can only be replayed when the states are supplied again (``replay(states=...)``).
The ``seed`` belongs to the agent (the emulator takes no seed); it is only carried to the manifest.

Log tuples (JSON friendly; the lists of a JSON round trip are accepted):
    ("p", mask, hold, release)          button press, ``mask`` in the universal key bits
    ("t", x, y, hold, release)          touch-screen tap at bottom-screen pixel (x, y), NDS only
    ("w", frames)                       idle frames
    ("L", sha1_of_state)                load_state (not replayable without the state bytes)
"""
from __future__ import annotations

import calendar
import ctypes
import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ares_u.gal.backends import MULTI_DLL
from ares_u.gal.games import ROOT, GameSpec, game

# Universal key bits = the GBA keypad register (A, B, SELECT, START, RIGHT, LEFT, UP, DOWN, R, L);
# mGBA (GB, GBC, GBA) and the melonDS wrapper take them as they are. X and Y exist on the DS only.
BUTTON_BITS: Mapping[str, int] = {
    "A": 1 << 0, "B": 1 << 1, "SELECT": 1 << 2, "START": 1 << 3, "RIGHT": 1 << 4, "LEFT": 1 << 5,
    "UP": 1 << 6, "DOWN": 1 << 7, "R": 1 << 8, "L": 1 << 9, "X": 1 << 10, "Y": 1 << 11,
}
BUTTONS: tuple[str, ...] = ("A", "B", "START", "SELECT", "UP", "DOWN", "LEFT", "RIGHT", "L", "R")
NDS_ONLY_MASK = BUTTON_BITS["X"] | BUTTON_BITS["Y"]
# universal button -> desmume.controls.Keys index - 1 (A=1, B=2, SELECT=3, START=4, RIGHT=5, LEFT=6,
# UP=7, DOWN=8, R=9, L=10, X=11, Y=12); the DeSmuME keypad mask is 1 << shift.
_DESMUME_SHIFT = {"A": 0, "B": 1, "SELECT": 2, "START": 3, "RIGHT": 4, "LEFT": 5, "UP": 6, "DOWN": 7, "R": 8,
                  "L": 9, "X": 10, "Y": 11}

NDS_W, NDS_H = 256, 192
# The DS real-time clock otherwise follows the host clock and leaks into the game (Gen 5 intro cutscenes and
# RNG seeds diverge between two runs of the same log). Both NDS backends are pinned to this start date; the
# clock then advances with emulated time only.
RTC_START = (2024, 1, 1, 12, 0, 0)  # year, month, day, hour, minute, second (UTC)
RTC_EPOCH_MS = calendar.timegm(RTC_START) * 1000
# mGBA (GB/GBC/GBA) needs the shim function ``ares_set_rtc_fake_epoch`` for the same pinning. The stock
# build_multi DLL may predate it (and be loaded by other processes, hence not rebuildable in place), so
# ``rtc_dll()`` also accepts the rebuilt copy under artifacts/pixel/build_rtc.
RTC_DLLS = (MULTI_DLL, ROOT / "artifacts" / "pixel" / "build_rtc" / "ares_mgba_multi.dll")
FPS_HINT: Mapping[str, float] = {"gb": 59.7275, "gbc": 59.7275, "gba": 59.7275, "nds": 59.8261}
# NDS emulator used when ``nds_backend`` is not given (see tests/test_pixel_env.py for the evidence).
DEFAULT_NDS_BACKEND = "desmume"
NDS_BACKENDS = ("desmume", "melonds")

LogEntry = tuple[Any, ...]


def button_mask(buttons: Iterable[str]) -> int:
    """Universal key mask of a set of button names (``ValueError`` on an unknown name)."""
    mask = 0
    for name in buttons:
        try:
            mask |= BUTTON_BITS[name]
        except KeyError:
            raise ValueError(f"unknown button {name!r}; expected one of {tuple(BUTTON_BITS)}") from None
    return mask


def buttons_of(mask: int) -> frozenset[str]:
    """Inverse of :func:`button_mask`."""
    return frozenset(name for name, bit in BUTTON_BITS.items() if mask & bit)


def desmume_keymask(mask: int) -> int:
    """Universal mask -> DeSmuME keypad mask (the stock ``nds_keymask`` drops L, R, X and Y)."""
    out = 0
    for name, shift in _DESMUME_SHIFT.items():
        if mask & BUTTON_BITS[name]:
            out |= 1 << shift
    return out


_RTC_DLL_CACHE: list[Path | None] = []


def rtc_dll() -> Path | None:
    """First mGBA shim DLL that exports ``ares_set_rtc_fake_epoch`` (None: GB/GBA clocks follow the host)."""
    if not _RTC_DLL_CACHE:
        found: Path | None = None
        for path in RTC_DLLS:
            if path.exists() and hasattr(ctypes.CDLL(str(path)), "ares_set_rtc_fake_epoch"):
                found = path
                break
        _RTC_DLL_CACHE.append(found)
    return _RTC_DLL_CACHE[0]


def rom_sha256(spec: GameSpec) -> str:
    digest = hashlib.sha256()
    with open(spec.rom, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Screen:
    """Rows ``[top, bottom)`` of the observation that belong to one physical screen."""
    name: str
    top: int
    bottom: int


def rgb555_to_rgb(raw: NDArray[np.uint16]) -> NDArray[np.uint8]:
    """DeSmuME display buffer (R in the low 5 bits) -> uint8 RGB with full-range 5-to-8 bit expansion."""
    value = raw.astype(np.uint16)
    out = np.empty(raw.shape + (3,), dtype=np.uint8)
    for channel, shift in enumerate((0, 5, 10)):
        five = ((value >> shift) & 0x1F).astype(np.uint8)
        out[..., channel] = (five << 3) | (five >> 2)
    return out


_SHARED_DESMUME: list[Any] = []


def shared_desmume() -> Any:
    """The process-wide DeSmuME instance. py-desmume crashes (access violation) if ``DeSmuME()`` is created again
    after ``destroy()`` in the same process, so every ``PixelEnv`` reuses one instance and just re-opens the ROM."""
    if not _SHARED_DESMUME:
        from desmume.emulator import DeSmuME

        _SHARED_DESMUME.append(DeSmuME())
    return _SHARED_DESMUME[0]


def make_desmume_bridge(spec: GameSpec) -> Any:
    """``DeSmuMEBridge`` over the shared instance (see :func:`shared_desmume`); ``close()`` keeps it alive."""
    import tempfile

    from ares_u.gal.backends import NDS_H as BRIDGE_H
    from ares_u.gal.backends import NDS_W as BRIDGE_W
    from ares_u.gal.backends import DeSmuMEBridge

    class SharedDeSmuMEBridge(DeSmuMEBridge):
        def __init__(self) -> None:  # DeSmuMEBridge.__init__ minus the DeSmuME() construction
            self.spec = spec
            self.coords = spec.coord_spec()
            self._emu: Any = shared_desmume()
            self._emu.open(str(spec.rom))
            self._emu.volume_set(0)
            self.width, self.height = BRIDGE_W, BRIDGE_H
            self._tmp = Path(tempfile.mkdtemp(prefix="ares_nds_"))
            self._loaded_state: bytes | None = None
            self.frame_count = 0

        def close(self) -> None:
            for item in self._tmp.glob("*"):
                item.unlink(missing_ok=True)
            self._tmp.rmdir()

    return SharedDeSmuMEBridge()


def melonds_rgb(bridge: Any, fast: bool = True) -> NDArray[np.uint8]:
    """Both melonDS screens as uint8 RGB (384, 256, 3).

    The stock ``MelonDSBridge.screens()`` goes through libretro.py's pure-Python ``screenshot()`` (~75 ms per
    frame) and then reads its RGBA output as BGR (red and blue swapped relative to DeSmuME). Here the driver's
    XRGB8888 frame buffer (bytes B, G, R, X) is converted directly with numpy; ``fast=False`` (or any driver that
    does not match) falls back to ``screenshot()`` (bytes R, G, B, A).
    """
    video = bridge._session.video
    if fast:
        current = getattr(video, "_current", video)
        frame, dims = getattr(current, "_frame", None), getattr(current, "_frame_dims", None)
        pixel_format = str(getattr(getattr(current, "_pixel_format", None), "name", ""))
        rotation = str(getattr(getattr(current, "_rotation", None), "name", "NONE"))
        if frame is not None and dims is not None and pixel_format == "XRGB8888" and rotation == "NONE":
            raw = np.frombuffer(frame, dtype=np.uint8)[: dims.height * dims.pitch].reshape(dims.height, dims.pitch)
            bgrx = raw[:, : dims.width * 4].reshape(dims.height, dims.width, 4)
            return np.ascontiguousarray(bgrx[..., 2::-1])
    shot = video.screenshot()
    if shot is None:
        return np.zeros((2 * NDS_H, NDS_W, 3), dtype=np.uint8)
    rgba = np.frombuffer(bytes(shot.data), dtype=np.uint8).reshape(shot.height, shot.width, 4)
    return np.ascontiguousarray(rgba[..., :3])


class PixelEnv:
    """Screen-only observation, button-only action emulator environment (see the module docstring)."""

    def __init__(self, game_key: str, *, nds_backend: str | None = None, seed: int = 0) -> None:
        self.spec: GameSpec = game(game_key)
        self.game_key = game_key
        self.console: str = self.spec.console
        self.backend: str = self._pick_backend(nds_backend)
        self.seed = seed
        self.fps_hint: float = FPS_HINT[self.console]
        self.log: list[LogEntry] = []
        self.frame_count = 0
        self.rtc_pinned = False  # True when the cartridge/console clock is fixed (see RTC_START)
        self.replayable = True  # False once a state was loaded (the log alone no longer defines the run)
        self._bridge: Any = None  # PRIVATE. Agent code must never touch it; referee_handle() is for scoring.
        self.native_size: tuple[int, int] = (0, 0)
        self.screens: tuple[Screen, ...] = ()
        self.power_on()

    # ------------------------------------------------------------------ construction
    def _pick_backend(self, nds_backend: str | None) -> str:
        if self.console != "nds":
            return "mgba"
        choice = (nds_backend or DEFAULT_NDS_BACKEND).lower()
        if choice not in NDS_BACKENDS:
            raise ValueError(f"unknown NDS backend {choice!r}; expected one of {NDS_BACKENDS}")
        return choice

    def _make_bridge(self) -> Any:
        if self.console != "nds":
            from ares_u.gal.backends import MGBAMultiBridge

            dll = rtc_dll()
            if dll is None:
                self.rtc_pinned = False
                return MGBAMultiBridge(self.spec)
            bridge = MGBAMultiBridge(self.spec, dll_path=dll)
            bridge._lib.ares_set_rtc_fake_epoch.argtypes = [ctypes.c_void_p, ctypes.c_int64]
            self.rtc_pinned = bool(bridge._lib.ares_set_rtc_fake_epoch(bridge._handle, RTC_EPOCH_MS))
            return bridge
        if self.backend == "melonds":
            from ares_u.gal.melonds import MelonDSBridge

            self.rtc_pinned = True
            year, month, day, hour, minute, second = RTC_START
            return MelonDSBridge(self.spec, extra_options={
                b"melonds_start_time_mode": b"absolute", b"melonds_start_time_absolute_year": str(year).encode(),
                b"melonds_start_time_absolute_month": str(month).encode(),
                b"melonds_start_time_absolute_day": str(day).encode(),
                b"melonds_start_time_absolute_hour": str(hour).encode(),
                b"melonds_start_time_absolute_minute": str(minute).encode(),
                b"melonds_start_time_absolute_second": str(second).encode()})
        from desmume.emulator import DeSmuME_Date, StartFrom

        self.rtc_pinned = True
        ds_bridge = make_desmume_bridge(self.spec)
        # DeSmuME takes the RTC from the host unless a movie is active: record a throw-away movie from a blank
        # start with a fixed date (the .dsm lands in the bridge's temp dir and is deleted by bridge.close()).
        date = DeSmuME_Date(*RTC_START, 0)
        ds_bridge._emu.movie.record(str(ds_bridge._tmp / "rtc.dsm"), "ares", StartFrom.START_BLANK, "", date)
        return ds_bridge

    def power_on(self) -> None:
        """Fresh boot: no save file, no savestate; clears ``log`` and ``frame_count``."""
        self.close()
        self._bridge = self._make_bridge()
        self.log = []
        self.frame_count = 0
        self.replayable = True
        if self.console == "nds":
            self.native_size = (2 * NDS_H, NDS_W)
            self.screens = (Screen("top", 0, NDS_H), Screen("bottom", NDS_H, 2 * NDS_H))
        else:
            self.native_size = (int(self._bridge.height), int(self._bridge.width))
            self.screens = (Screen("main", 0, self.native_size[0]),)

    def close(self) -> None:
        bridge, self._bridge = self._bridge, None
        if bridge is not None:
            if self.console == "nds" and self.backend == "desmume":
                movie = bridge._emu.movie  # the RTC-pinning movie keeps its file open until stopped
                if movie.is_active():
                    movie.stop()
            bridge.close()

    def __enter__(self) -> PixelEnv:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ observation
    def observe(self) -> NDArray[np.uint8]:
        """Current frame as a fresh ``uint8[H, W, 3]`` RGB array (NDS: top screen above bottom screen)."""
        bridge = self._bridge
        if self.console != "nds":
            packed = bridge.framebuffer()  # uint32 (H, W), bytes R, G, B, X (little endian)
            rgb: NDArray[np.uint8] = np.ascontiguousarray(packed.view(np.uint8).reshape(packed.shape + (4,))[..., :3])
            return rgb
        if self.backend == "melonds":
            return melonds_rgb(bridge)
        raw = np.ctypeslib.as_array(bridge._emu.display_buffer(), shape=(2 * NDS_H * NDS_W,))
        return rgb555_to_rgb(raw.reshape(2 * NDS_H, NDS_W))

    def frame_hash(self) -> str:
        """sha1 (hex) of the current observation bytes."""
        return hashlib.sha1(self.observe().tobytes()).hexdigest()

    def screen(self, name: str) -> NDArray[np.uint8]:
        """Convenience crop of one physical screen out of ``observe()``."""
        for item in self.screens:
            if item.name == name:
                return self.observe()[item.top:item.bottom]
        raise KeyError(f"no screen {name!r}; this console has {[s.name for s in self.screens]}")

    # ------------------------------------------------------------------ actions
    def _set_keys(self, mask: int) -> None:
        if self.console == "nds" and self.backend == "desmume":
            self._bridge._emu.input.keypad_update(desmume_keymask(mask))
        else:
            self._bridge.set_hardware_keys(mask)

    def _step(self, frames: int) -> None:
        step = self._bridge.step_frame
        for _ in range(frames):
            step()
        self.frame_count += frames

    def press(self, buttons: frozenset[str] | set[str], hold: int = 8, release: int = 8) -> None:
        """Hold ``buttons`` for ``hold`` frames, then release them and idle ``release`` frames."""
        mask = button_mask(buttons)
        if (mask & NDS_ONLY_MASK) and self.console != "nds":
            raise ValueError(f"X/Y exist only on the DS, not on {self.console}")
        if hold < 0 or release < 0:
            raise ValueError("hold and release must be >= 0")
        self.log.append(("p", mask, hold, release))
        self._set_keys(mask)
        self._step(hold)
        self._set_keys(0)
        self._step(release)

    def touch(self, x: int, y: int, hold: int = 8, release: int = 8) -> None:
        """Tap the DS touch screen at bottom-screen pixel (x, y) (0 <= x < 256, 0 <= y < 192)."""
        if self.console != "nds":
            raise ValueError(f"{self.console} has no touch screen")
        if not (0 <= x < NDS_W and 0 <= y < NDS_H) or hold < 0 or release < 0:
            raise ValueError("touch position or timing out of range")
        self.log.append(("t", x, y, hold, release))
        if self.backend == "melonds":
            self._bridge.touch(x, y)
        else:
            self._bridge._emu.input.touch_set_pos(x, y)
        self._step(hold)
        if self.backend == "melonds":
            self._bridge.release_touch()
        else:
            self._bridge._emu.input.touch_release()
        self._step(release)

    def wait(self, frames: int) -> None:
        """Idle (no key held) for ``frames`` frames."""
        if frames < 0:
            raise ValueError("frames must be >= 0")
        self.log.append(("w", frames))
        self._step(frames)

    # ------------------------------------------------------------------ states
    def save_state(self) -> bytes:
        """Emulator savestate (backend specific: NDS states of different backends are not interchangeable)."""
        state: bytes = self._bridge.save_state()
        return state

    def load_state(self, state: bytes) -> None:
        """Restore a savestate. Logged by digest only: the log alone no longer reproduces the run."""
        self._bridge.load_state(state)
        self.log.append(("L", hashlib.sha1(state).hexdigest()))
        self.replayable = False
        self._set_keys(0)

    # ------------------------------------------------------------------ replay
    def apply(self, entry: Sequence[Any], states: Mapping[str, bytes] | None = None) -> None:
        """Re-execute one log entry (tuple, or the list a JSON round trip produces)."""
        kind = entry[0]
        if kind == "p":
            self.press(buttons_of(int(entry[1])), int(entry[2]), int(entry[3]))
        elif kind == "t":
            self.touch(int(entry[1]), int(entry[2]), int(entry[3]), int(entry[4]))
        elif kind == "w":
            self.wait(int(entry[1]))
        elif kind == "L":
            if not states or entry[1] not in states:
                raise ValueError("log loads a savestate that was not supplied: pass replay(states={sha1: bytes})")
            self.load_state(states[entry[1]])
        else:
            raise ValueError(f"unknown log entry {entry!r}")

    @classmethod
    def replay(cls, game_key: str, log: Iterable[Sequence[Any]], *, nds_backend: str | None = None, seed: int = 0,
               states: Mapping[str, bytes] | None = None) -> PixelEnv:
        """New environment, ``power_on()`` and the whole ``log`` re-executed (bit-identical frames)."""
        env = cls(game_key, nds_backend=nds_backend, seed=seed)
        for entry in log:
            env.apply(entry, states)
        return env

    def run_to(self, log: Iterable[Sequence[Any]], checkpoints: Iterable[int]) -> dict[int, str]:
        """Replay ``log`` on this freshly powered-on env; return ``{frame: frame_hash}`` at every checkpoint
        frame reached on a log-entry boundary (used by :func:`ares_u.pixel.record.verify`)."""
        wanted = set(checkpoints)
        seen: dict[int, str] = {}
        if self.frame_count in wanted:
            seen[self.frame_count] = self.frame_hash()
        for entry in log:
            self.apply(entry)
            if self.frame_count in wanted:
                seen[self.frame_count] = self.frame_hash()
        return seen


def referee_handle(env: PixelEnv) -> Any:
    """The raw emulator bridge (RAM readers included) for the *referee* that scores a run.

    Not exported from ``ares_u.pixel``: import it explicitly (``from ares_u.pixel.env import referee_handle``)
    and never from agent code. The agent perceives pixels only.
    """
    return env._bridge


def rom_path(game_key: str) -> Path:
    return game(game_key).rom
