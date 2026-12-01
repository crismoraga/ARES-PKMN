"""Offline emulator rig used to build the vision test clips.

RAM is read ONLY here (labelling: position, in-battle flag, HP values); ``ares_u/pixel/vision.py`` never
sees anything but RGB frames.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ares_u.gal.backends import (GBA_A, GBA_B, GBA_DOWN, GBA_LEFT, GBA_RIGHT, GBA_SELECT, GBA_START,  # noqa: E402
                                 GBA_UP, make_bridge)
from ares_u.gal.games import GAMES  # noqa: E402

STATES = ROOT / "artifacts" / "pixel" / "states"
SHOTS = ROOT / "artifacts" / "pixel" / "shots"
CLIPS = ROOT / "artifacts" / "pixel" / "clips"
KEYS = {"A": GBA_A, "B": GBA_B, "START": GBA_START, "SELECT": GBA_SELECT, "UP": GBA_UP, "DOWN": GBA_DOWN,
        "LEFT": GBA_LEFT, "RIGHT": GBA_RIGHT, "": 0}
DIRS = ("UP", "DOWN", "LEFT", "RIGHT")
DELTA = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
HOLD, REL = 6, 18  # the agent's cadence: 24 frames per action


def to_rgb(fb: np.ndarray) -> np.ndarray:
    return np.stack([fb & 0xFF, (fb >> 8) & 0xFF, (fb >> 16) & 0xFF], axis=-1).astype(np.uint8)


def be16(raw: bytes, at: int) -> int:
    return int.from_bytes(raw[at:at + 2], "big")


def le16(raw: bytes, at: int) -> int:
    return int.from_bytes(raw[at:at + 2], "little")


class Rig:
    def __init__(self, game: str, state: str | None = None) -> None:
        self.game = game
        self.spec = GAMES[game]
        self.console = self.spec.console
        if game in ("firered", "emerald"):  # states come from the native E2 bridge (ares_mgba.dll)
            from ares_u.nav.env import DEFAULT_DLL, DEFAULT_ROMS
            from core.bridge.ffi_mgba import NativeLibMGBABridge
            self.bridge: Any = NativeLibMGBABridge(str(DEFAULT_DLL), DEFAULT_ROMS[game], is_emerald=game == "emerald")
        else:
            self.bridge = make_bridge(self.spec)
        self.adapter4: Any = None
        if self.console == "nds" and game in ("platino", "heartgold"):
            from ares_u.gen4.adapter import Gen4Adapter
            self.adapter4 = Gen4Adapter(self.bridge, game)
        self.recording = False
        self._ib = False
        self.frames: list[np.ndarray] = []
        self.pos: list[tuple[int, int, int, int]] = []
        self.keys: list[str] = []
        self.hp: list[tuple[int, int, int, int]] = []
        self.inbattle: list[int] = []
        self.bounds: list[int] = []
        self.meta: dict[str, Any] = {}
        if state:
            self.load(state)

    # ------------------------------------------------------------------ emulation
    def load(self, name: str, settle: bool = True) -> None:
        self.bridge.load_state((STATES / name).read_bytes())
        self.bridge.set_hardware_keys(0)
        if settle:
            self.settle()
        else:
            self.bridge.step_frame()

    def settle(self, max_frames: int = 400, min_frames: int = 90) -> None:
        """Run key-less frames until the picture is stable (mean luma constant for 12 frames, after at least
        ``min_frames``: emulators flash for ~40 frames after a state load): a state saved mid-step or mid-fade
        finishes it before a clip starts."""
        last_mean, stable = -1.0, 0
        for n in range(max_frames):
            self.bridge.step_frame()
            mean = float(self.frame().mean())
            stable = stable + 1 if abs(mean - last_mean) < 0.4 else 0
            last_mean = mean
            if stable >= 12 and n >= min_frames:
                break

    def frame(self) -> np.ndarray:
        """RGB frame: the screen of GB/GBC/GBA; both NDS screens stacked (384, 256, 3) -- top above bottom."""
        if self.console == "nds":
            emu = getattr(self.bridge, "_emu", None)
            if emu is not None and not hasattr(self.bridge, "screens"):  # DeSmuME
                from ares_u.gal.backends import rgb555_to_xbgr
                raw = np.ctypeslib.as_array(emu.display_buffer(), shape=(384 * 256,)).reshape(384, 256)
                return to_rgb(rgb555_to_xbgr(raw))
            if hasattr(self.bridge, "screens"):  # melonDS
                return np.asarray(self.bridge.screens())
        return to_rgb(self.bridge.framebuffer())

    def step(self, key: str = "", n: int = 1) -> None:
        self.bridge.set_hardware_keys(KEYS[key])
        for _ in range(n):
            self.bridge.step_frame()
            if self.recording:
                self._record(key)

    def press(self, key: str, hold: int = HOLD, rel: int = REL) -> None:
        self.step(key, hold)
        self.step("", rel)
        if self.recording:
            self.bounds.append(len(self.frames) - 1)

    def wait(self, n: int) -> None:
        self.step("", n)

    # ------------------------------------------------------------------ labelling reads (RAM)
    def cell(self) -> tuple[int, int, int, int]:
        try:
            if self.adapter4 is not None:
                p = self.adapter4.player()
                return (0, p.map_id, p.x, p.z)
            c = self.bridge.get_player_coords_and_map()
            return (c["map_group"], c["map_num"], c["x"], c["y"])
        except Exception:
            return (-1, -1, -1, -1)

    def in_battle(self) -> bool:
        g = self.game
        try:
            if g == "rojo":
                return self.bridge.read(0xD057 + 5, 1)[0] not in (0, 0xFF)
            if g == "cristal":
                return self.bridge.read(0xD22D, 1, 1)[0] in (1, 2)
            if g in ("firered", "emerald"):
                return bool(self.bridge.is_in_battle()[0])
            if g == "platino":
                return self.bridge.read(0x02101FE8, 4) != b"\0\0\0\0"
        except Exception:
            return False
        return False

    def hp_values(self) -> tuple[int, int, int, int]:
        """(enemy_hp, enemy_max, player_hp, player_max) from RAM, or -1s."""
        g = self.game
        try:
            if g == "rojo":
                e = self.bridge.read(0xCFE5 + 5, 29)
                p = self.bridge.read(0xD014 + 5, 29)
                return (be16(e, 1), be16(e, 15), be16(p, 1), be16(p, 15))
            if g == "cristal":
                e = self.bridge.read(0xD206, 32, 1)
                p = self.bridge.read(0xC62C, 32)
                return (be16(e, 16), be16(e, 18), be16(p, 16), be16(p, 18))
            if g in ("firered", "emerald"):
                base = 0x2023BE4 if g == "firered" else 0x2024084
                raw = bytes(self.bridge.read_memory(base, 0x58 * 2))
                return (le16(raw, 0x58 + 0x28), le16(raw, 0x58 + 0x2C), le16(raw, 0x28), le16(raw, 0x2C))
            if self.adapter4 is not None:
                st = self.adapter4.battle()
                if st is not None:
                    return (st.enemy.hp, st.enemy.max_hp, st.me.hp, st.me.max_hp)
        except Exception:
            pass
        return (-1, -1, -1, -1)

    # ------------------------------------------------------------------ clips
    def begin(self, **meta: Any) -> None:
        self.recording = True
        self.frames, self.pos, self.keys, self.hp, self.inbattle, self.bounds = [], [], [], [], [], [0]
        self.meta = dict(meta)
        self._record("")

    def _record(self, key: str) -> None:
        self.frames.append(self.frame())
        self.pos.append(self.cell())
        self.keys.append(key)
        self._ib = self.in_battle()
        self.hp.append(self.hp_values() if self._ib else (-1, -1, -1, -1))
        self.inbattle.append(1 if self._ib else 0)

    def trim(self, start: int, stop: int) -> None:
        """Keep frames ``[start, stop)``; step bounds are shifted accordingly (those outside are dropped)."""
        start, stop = max(0, start), min(len(self.frames), stop)
        for name in ("frames", "pos", "keys", "hp", "inbattle"):
            setattr(self, name, getattr(self, name)[start:stop])
        self.bounds = [0] + [b - start for b in self.bounds if start < b < stop]

    def end(self, name: str, label: str, **meta: Any) -> Path:
        self.recording = False
        CLIPS.mkdir(parents=True, exist_ok=True)
        path = CLIPS / f"{self.game}_{name}.npz"
        self.meta.update(meta)
        np.savez_compressed(path, frames=np.stack(self.frames), pos=np.array(self.pos, dtype=np.int32),
                            keys=np.array(self.keys), hp=np.array(self.hp, dtype=np.int32),
                            inbattle=np.array(self.inbattle, dtype=np.int8), bounds=np.array(self.bounds, dtype=np.int32),
                            label=label, game=self.game, console=self.console, meta=json.dumps(self.meta))
        print(f"  clip {path.name}: {len(self.frames)} frames, label={label} {self.meta}", flush=True)
        return path

    def shot(self, name: str, scale: int = 3, frame: np.ndarray | None = None) -> None:
        from PIL import Image
        SHOTS.mkdir(parents=True, exist_ok=True)
        rgb = self.frame() if frame is None else frame
        Image.fromarray(rgb).resize((rgb.shape[1] * scale, rgb.shape[0] * scale), Image.NEAREST).save(SHOTS / f"{name}.png")

    def save_state(self, name: str) -> None:
        (STATES / name).write_bytes(self.bridge.save_state())

    def close(self) -> None:
        self.bridge.close()


def goto(rig: Rig, tx: int, ty: int, order: str = "xy", max_steps: int = 60) -> tuple[int, int, int, int]:
    """Greedy axis-by-axis walk to tile (tx, ty) using RAM position (labelling only)."""
    for _ in range(max_steps):
        _, _, x, y = rig.cell()
        if (x, y) == (tx, ty):
            break
        dx, dy = tx - x, ty - y
        keys = []
        if dx:
            keys.append("RIGHT" if dx > 0 else "LEFT")
        if dy:
            keys.append("DOWN" if dy > 0 else "UP")
        if order == "yx":
            keys.reverse()
        before = rig.cell()
        for k in keys:
            rig.press(k)
            if rig.cell() != before:
                break
    return rig.cell()
