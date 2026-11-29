"""Tests of the pixel-only environment (ares_u/pixel): button masks, logging, manifests and, for every
console family whose ROM and emulator backend exist locally, boot + determinism + replay."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ares_u.gal.backends import MULTI_DLL, nds_keymask
from ares_u.gal.games import GAMES
from ares_u.gal.melonds import DEFAULT_CORE
from ares_u.pixel import BUTTON_BITS, BUTTONS, PixelEnv, button_mask, buttons_of
from ares_u.pixel.env import Screen, desmume_keymask, melonds_rgb, referee_handle, rom_sha256
from ares_u.pixel.record import (checkpoint, load_manifest, manifest_from_env, mismatches, new_manifest,
                                 save_manifest, verify)

# --------------------------------------------------------------------------------------- pure unit tests


def test_button_mask_matches_gba_keypad_bits() -> None:
    expected = {"A": 0, "B": 1, "SELECT": 2, "START": 3, "RIGHT": 4, "LEFT": 5, "UP": 6, "DOWN": 7, "R": 8, "L": 9}
    assert set(BUTTONS) == set(expected)
    for name, bit in expected.items():
        assert button_mask({name}) == 1 << bit == BUTTON_BITS[name]
    assert button_mask(frozenset({"A", "START"})) == 0b1001
    assert button_mask(set()) == 0


def test_button_mask_round_trip_and_unknown_button() -> None:
    for names in (frozenset({"UP", "A"}), frozenset(BUTTONS), frozenset({"L", "R", "SELECT"}), frozenset()):
        assert buttons_of(button_mask(names)) == names
    with pytest.raises(ValueError, match="unknown button"):
        button_mask({"TURBO"})
    with pytest.raises(ValueError):
        button_mask({"a"})  # names are case sensitive


def test_desmume_keymask_covers_l_r_x_y_and_agrees_with_stock_mapping() -> None:
    for name in ("A", "B", "SELECT", "START", "RIGHT", "LEFT", "UP", "DOWN"):
        assert desmume_keymask(button_mask({name})) == nds_keymask(button_mask({name}))
    assert desmume_keymask(button_mask({"R"})) == 1 << 8  # Keys.KEY_R = 9
    assert desmume_keymask(button_mask({"L"})) == 1 << 9  # Keys.KEY_L = 10
    assert desmume_keymask(button_mask({"X"})) == 1 << 10 and desmume_keymask(button_mask({"Y"})) == 1 << 11
    assert nds_keymask(button_mask({"L"})) == 0  # the stock bridge mapping drops L: why env.py has its own


class FakeBridge:
    """Stands in for an emulator: the frame is a counter pattern, so no ROM is needed."""

    def __init__(self) -> None:
        self.width, self.height, self.frame_count, self.keys = 160, 144, 0, 0
        self.closed = False
        self.held_log: list[tuple[int, int]] = []

    def step_frame(self) -> None:
        self.frame_count += 1
        self.held_log.append((self.frame_count, self.keys))

    def set_hardware_keys(self, mask: int) -> None:
        self.keys = mask

    def framebuffer(self) -> Any:
        base = np.full((144, 160), self.frame_count * 0x010101 + self.keys, dtype=np.uint32)
        return base

    def save_state(self) -> bytes:
        return self.frame_count.to_bytes(4, "little")

    def load_state(self, state: bytes) -> None:
        self.frame_count = int.from_bytes(state, "little")

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_env(monkeypatch: pytest.MonkeyPatch) -> PixelEnv:
    monkeypatch.setattr(PixelEnv, "_make_bridge", lambda self: FakeBridge())
    return PixelEnv("rojo")


def test_press_wait_log_and_frame_accounting(fake_env: PixelEnv) -> None:
    env = fake_env
    assert env.console == "gb" and env.native_size == (144, 160) and env.frame_count == 0
    assert env.screens == (Screen("main", 0, 144),)
    env.press({"A", "UP"}, hold=3, release=2)
    env.wait(5)
    env.press(frozenset({"START"}))
    assert env.frame_count == 3 + 2 + 5 + 8 + 8
    assert env.log == [("p", button_mask({"A", "UP"}), 3, 2), ("w", 5), ("p", button_mask({"START"}), 8, 8)]
    held = env._bridge.held_log
    assert [keys for _, keys in held[:5]] == [button_mask({"A", "UP"})] * 3 + [0, 0]  # held then released
    assert all(keys == 0 for _, keys in held[5:10])
    obs = env.observe()
    assert obs.shape == (144, 160, 3) and obs.dtype == np.uint8


def test_invalid_actions_are_rejected_and_not_logged(fake_env: PixelEnv) -> None:
    for call in (lambda: fake_env.press({"X"}), lambda: fake_env.press({"A"}, hold=-1), lambda: fake_env.wait(-1),
                 lambda: fake_env.press({"nope"}), lambda: fake_env.touch(1, 1)):
        with pytest.raises(ValueError):
            call()
    assert fake_env.log == [] and fake_env.frame_count == 0


def test_frame_hash_tracks_pixels_and_power_on_resets(fake_env: PixelEnv) -> None:
    env = fake_env
    first = env.frame_hash()
    assert env.frame_hash() == first  # pure function of the screen
    env.wait(1)
    assert env.frame_hash() != first
    old_bridge = env._bridge
    env.power_on()
    assert old_bridge.closed and env.frame_count == 0 and env.log == [] and env.frame_hash() == first


def test_load_state_is_logged_but_makes_the_run_unreplayable(fake_env: PixelEnv) -> None:
    env = fake_env
    env.wait(10)
    state = env.save_state()
    env.wait(5)
    env.load_state(state)
    assert env.log[-1][0] == "L" and not env.replayable
    with pytest.raises(ValueError, match="savestate"):
        manifest_from_env(env, "t")
    with pytest.raises(ValueError, match="not supplied"):
        PixelEnv.apply(env, env.log[-1])


def test_referee_handle_is_not_exported_and_the_public_surface_has_no_ram_reader(fake_env: PixelEnv) -> None:
    import ares_u.pixel as package

    assert not hasattr(package, "referee_handle") and "referee_handle" not in package.__all__
    assert referee_handle(fake_env) is fake_env._bridge
    public = {name for name in dir(PixelEnv) if not name.startswith("_")}
    assert not public & {"read", "ram", "get_player_coords_and_map", "bridge", "is_in_battle"}


def test_manifest_round_trip(tmp_path: Path) -> None:
    log = [("p", 9, 8, 8), ("w", 60), ("t", 128, 90, 8, 8)]
    manifest = new_manifest("platino", "ab" * 32, log, seed=7, agent_version="pixel-0.1", backend="desmume",
                            checkpoints=[{"frame": 76, "frame_hash": "f" * 40}])
    path = save_manifest(manifest, tmp_path / "run" / "m.json")
    loaded = load_manifest(path)
    assert loaded["log"] == log and loaded["seed"] == 7 and loaded["agent_version"] == "pixel-0.1"
    assert loaded["checkpoints"] == [{"frame": 76, "frame_hash": "f" * 40}]
    assert set(json.loads(path.read_text())) >= {"game", "rom_sha256", "seed", "agent_version", "log", "checkpoints"}
    bad = dict(manifest, version=99)
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="version"):
        load_manifest(path)


def test_verify_rejects_non_replayable_manifests_without_touching_an_emulator() -> None:
    manifest = new_manifest("rojo", "00", [("L", "deadbeef")])
    assert not verify(manifest) and "savestate" in mismatches(manifest)[0]
    manifest = new_manifest("rojo", "00", [("w", 1)])
    manifest["start"] = "state"
    assert not verify(manifest)


# --------------------------------------------------------------------------------------- emulator tests

# 3 x 200 frames of fixed input: boot screens, START/A mashing, D-pad, a held chord, idle.
SCRIPT: tuple[tuple[Any, ...], ...] = (
    ("w", 90), ("p", {"START"}), ("p", {"A"}), ("w", 60), ("p", {"A"}), ("p", {"DOWN"}), ("p", {"A"}), ("w", 90),
    ("p", {"B"}), ("p", {"A", "START"}), ("w", 40), ("p", {"UP"}, 4, 4), ("p", {"RIGHT"}, 12, 4), ("p", {"L"}),
    ("p", {"R"}), ("p", {"SELECT"}), ("w", 60), ("p", {"A"}), ("p", {"A"}), ("p", {"B"}), ("w", 28),
)
CHECK_EVERY = 100


def run_script(env: PixelEnv, script: tuple[tuple[Any, ...], ...] = SCRIPT,
               colors: list[int] | None = None) -> dict[int, str]:
    """Execute the script; frame -> frame_hash at about every ``CHECK_EVERY`` frames (entry boundaries).
    ``colors`` (optional) collects the number of distinct colors of each checkpoint frame."""
    hashes = {env.frame_count: env.frame_hash()}
    next_at = CHECK_EVERY
    for item in script:
        if item[0] == "w":
            env.wait(item[1])
        else:
            env.press(frozenset(item[1]), *item[2:])
        if env.frame_count >= next_at:
            hashes[env.frame_count] = env.frame_hash()
            if colors is not None:
                colors.append(len(np.unique(env.observe().reshape(-1, 3), axis=0)))
            next_at = env.frame_count + CHECK_EVERY
    hashes[env.frame_count] = env.frame_hash()
    return hashes


def skip_reason(key: str, backend: str) -> str | None:
    spec = GAMES[key]
    if not spec.rom.exists():
        return f"ROM not found: {spec.rom}"
    if spec.console != "nds":
        return None if MULTI_DLL.exists() else f"mGBA multi-core shim not built: {MULTI_DLL}"
    if backend == "desmume":
        return None if importlib.util.find_spec("desmume") else "py-desmume is not installed"
    if backend == "melonds":
        if not importlib.util.find_spec("libretro"):
            return "libretro.py is not installed"
        return None if DEFAULT_CORE.exists() else f"melonDS DS libretro core not found: {DEFAULT_CORE}"
    return f"unknown backend {backend}"


CASES: list[Any] = []
for _key, _spec in GAMES.items():
    for _backend in (("desmume", "melonds") if _spec.console == "nds" else ("mgba",)):
        CASES.append(pytest.param(_key, _backend, id=f"{_key}-{_backend}"))


def need(key: str, backend: str) -> None:
    reason = skip_reason(key, backend)
    if reason:
        pytest.skip(reason)


def make_env(key: str, backend: str) -> PixelEnv:
    return PixelEnv(key, nds_backend=None if backend == "mgba" else backend)


@pytest.fixture(scope="module")
def reference() -> dict[tuple[str, str], dict[str, Any]]:
    """Cache: the first run of every (game, backend), shared by the tests of this module."""
    return {}


def first_run(reference: dict[tuple[str, str], dict[str, Any]], key: str, backend: str) -> dict[str, Any]:
    need(key, backend)
    if (key, backend) not in reference:
        with make_env(key, backend) as env:
            frame0 = env.observe()
            colors: list[int] = []
            hashes = run_script(env, colors=colors)
            last = env.observe()
            reference[(key, backend)] = {"hashes": hashes, "log": list(env.log), "frames": env.frame_count,
                                         "frame0": frame0, "last": last, "colors": colors, "native_size": env.native_size,
                                         "screens": env.screens, "console": env.console, "fps_hint": env.fps_hint}
    return reference[(key, backend)]


@pytest.mark.parametrize(("key", "backend"), CASES)
def test_boot_and_observation_format(reference: dict[tuple[str, str], dict[str, Any]], key: str, backend: str) -> None:
    run = first_run(reference, key, backend)
    spec = GAMES[key]
    assert run["frames"] >= 600 and run["console"] == spec.console and 55 < run["fps_hint"] < 65
    for image in (run["frame0"], run["last"]):
        assert image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3
        assert image.shape[:2] == run["native_size"]
    rows = {"gb": (144, 160), "gbc": (144, 160), "gba": (160, 240), "nds": (384, 256)}[spec.console]
    assert run["native_size"] == rows
    if spec.console == "nds":
        assert [(s.name, s.top, s.bottom) for s in run["screens"]] == [("top", 0, 192), ("bottom", 192, 384)]
    else:
        assert [(s.name, s.top, s.bottom) for s in run["screens"]] == [("main", 0, rows[0])]
    assert max(run["colors"]) >= 3, "the screen never showed more than a flat color: the game did not boot"
    assert len(set(run["hashes"].values())) >= 3, "the screen never changed during the script"


@pytest.mark.parametrize(("key", "backend"), CASES)
def test_two_independent_envs_give_identical_frame_hashes(reference: dict[tuple[str, str], dict[str, Any]],
                                                          key: str, backend: str) -> None:
    run = first_run(reference, key, backend)
    with make_env(key, backend) as other:
        assert run_script(other) == run["hashes"]
        assert other.log == run["log"]


@pytest.mark.parametrize(("key", "backend"), CASES)
def test_replay_of_the_log_reproduces_the_run(reference: dict[tuple[str, str], dict[str, Any]], key: str,
                                              backend: str, tmp_path: Path) -> None:
    run = first_run(reference, key, backend)
    json_log = json.loads(json.dumps(run["log"]))  # lists, as read back from a manifest file
    with PixelEnv.replay(key, json_log, nds_backend=None if backend == "mgba" else backend) as replayed:
        assert replayed.frame_count == run["frames"]
        assert replayed.frame_hash() == run["hashes"][run["frames"]]
    # and through the manifest: record -> save -> load -> verify
    cps = [{"frame": f, "frame_hash": h} for f, h in run["hashes"].items() if f > 0]
    manifest = new_manifest(key, rom_sha256(GAMES[key]), run["log"],
                            seed=3, agent_version="test", backend="" if backend == "mgba" else backend, checkpoints=cps)
    loaded = load_manifest(save_manifest(manifest, tmp_path / "m.json"))
    assert verify(loaded), mismatches(loaded)
    tampered = dict(loaded, checkpoints=[dict(cps[-1], frame_hash="0" * 40)])
    assert not verify(tampered)


@pytest.mark.parametrize(("key", "backend"), CASES)
def test_power_on_restarts_from_scratch(key: str, backend: str) -> None:
    need(key, backend)
    with make_env(key, backend) as env:
        env.press({"START"})
        env.wait(100)
        before = env.frame_hash()
        env.power_on()
        assert env.frame_count == 0 and env.log == [] and env.replayable
        env.press({"START"})
        env.wait(100)
        assert env.frame_hash() == before


def test_manifest_from_env_checkpoint_helpers_with_a_real_game() -> None:
    need("rojo", "mgba")
    with PixelEnv("rojo") as env:
        env.wait(30)
        manifest = manifest_from_env(env, "t", [checkpoint(env)])
        env.wait(10)
    assert verify(manifest)
    assert manifest["rom_sha256"] == rom_sha256(GAMES["rojo"])


def test_gb_rejects_ds_only_inputs_and_logs_state_loads() -> None:
    need("rojo", "mgba")
    with PixelEnv("rojo") as env:
        env.wait(200)
        state = env.save_state()
        env.press({"START"})
        env.wait(60)
        env.load_state(state)
        assert env.log[-1][0] == "L" and not env.replayable
        with pytest.raises(ValueError, match="X/Y"):
            env.press({"X"})
        with pytest.raises(ValueError, match="touch"):
            env.touch(10, 10)


def test_nds_touch_and_shoulder_buttons_are_logged_and_replay() -> None:
    need("platino", "desmume")
    with PixelEnv("platino", nds_backend="desmume") as env:
        env.wait(60)
        env.touch(128, 90, hold=4, release=4)
        env.press({"L", "R", "X", "Y"}, hold=2, release=2)
        digest, log = env.frame_hash(), list(env.log)
        with pytest.raises(ValueError):
            env.touch(256, 0)
    with PixelEnv.replay("platino", log, nds_backend="desmume") as again:
        assert again.frame_hash() == digest


@pytest.mark.parametrize(("key", "backend"), CASES)
def test_savestate_continuation_is_deterministic(key: str, backend: str) -> None:
    """After load_state the same inputs give the same frames. Only DeSmuME re-renders the restored picture at once;
    mGBA and melonDS keep showing the last frame rendered before the load until the next step."""
    need(key, backend)
    with make_env(key, backend) as env:
        env.wait(300)
        state, before = env.save_state(), env.frame_hash()
        for _ in range(3):
            env.press({"A"})
        env.wait(30)
        after = env.frame_hash()
        env.load_state(state)
        if backend == "desmume":
            assert env.frame_hash() == before
        for _ in range(3):
            env.press({"A"})
        env.wait(30)
        assert env.frame_hash() == after
        assert not env.replayable


@pytest.mark.parametrize(("key", "backend"), CASES)
def test_clock_is_pinned(key: str, backend: str) -> None:
    """The cartridge/console real-time clock must not follow the host (needs the fake-epoch shim for mGBA)."""
    need(key, backend)
    with make_env(key, backend) as env:
        assert env.rtc_pinned, "RTC follows the host clock: rebuild native/multi (ares_set_rtc_fake_epoch)"


def test_melonds_direct_conversion_matches_screenshot_and_desmume_colors() -> None:
    need("heartgold", "melonds")
    need("heartgold", "desmume")
    with make_env("heartgold", "melonds") as env:
        env.wait(900)
        fast, slow = melonds_rgb(env._bridge), melonds_rgb(env._bridge, fast=False)
        assert fast.shape == (384, 256, 3) and np.array_equal(fast, slow)
    with make_env("heartgold", "desmume") as other:
        other.wait(900)
        mad = np.abs(other.observe().astype(float) - fast.astype(float)).mean()
        swapped = np.abs(other.observe().astype(float) - fast[..., ::-1].astype(float)).mean()
    assert mad < 5 < swapped, "melonDS and DeSmuME disagree on the channel order"
