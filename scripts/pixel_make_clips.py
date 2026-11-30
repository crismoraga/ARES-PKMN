"""Record short labelled clips (RGB frames + RAM labels) for the pixel-vision tests.

    .venv/Scripts/python.exe scripts/pixel_make_clips.py <game> [walk|battle|dialog|menu ...]

Labels come from what the script does with the buttons plus RAM reads (position, battle flag, HP). RAM is
read ONLY here; ``ares_u/pixel/vision.py`` sees RGB frames only. One NDS emulator per process, so run one
game per invocation. Clips go to ``artifacts/pixel/clips/<game>_<name>.npz``; start states are copies under
``artifacts/pixel/states``.

Clip fields: frames (T,H,W,3 uint8), pos (T,4: group, map, x, y), keys (T), hp (T,4: enemy hp/max, player
hp/max, -1 outside battle), inbattle (T), bounds (frame index after each 24-frame agent step), label, meta.
"""
from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import numpy as np

sys.path.insert(0, __file__.rsplit("scripts", 1)[0] + "scripts")
from _pixel_rig import DIRS, Rig  # noqa: E402


def probe_dir(rig: Rig, state: str, key: str, steps: int = 3) -> tuple[str, Any]:
    """Reload ``state``, press ``key`` ``steps`` times, classify by RAM: walk / bump / map_change."""
    rig.load(state)
    start = rig.cell()
    cells = [start]
    for _ in range(steps):
        rig.press(key)
        cells.append(rig.cell())
    if cells[-1][:2] != start[:2]:
        return "map_change", cells
    moved = [(c[2] - start[2], c[3] - start[3]) for c in cells]
    if moved[-1] == (0, 0):
        return "bump", cells
    return "walk", cells


def record_dirs(rig: Rig, state: str, tag: str, dirs: tuple[str, ...] = DIRS, steps: int = 3,
                want: tuple[str, ...] = ("walk", "bump")) -> list[tuple[str, str]]:
    """One clip per direction from ``state`` for walks, bumps and map changes (classified by RAM)."""
    saved = []
    for key in dirs:
        kind, cells = probe_dir(rig, state, key, steps)
        if kind not in want:
            print(f"  {tag} {key}: {kind} {cells[-1]} (skipped)")
            continue
        rig.load(state)
        rig.begin(tag=tag, key=key, state=state, kind=kind)
        for _ in range(steps):
            rig.press(key)
        start, end = tuple(rig.pos[0]), tuple(rig.pos[-1])
        rig.end(f"{kind}_{key.lower()}_{tag}", kind, dpos=[end[2] - start[2], end[3] - start[3]],
                step_pos=[list(rig.pos[b]) for b in rig.bounds])
        saved.append((kind, key))
    return saved


def record_idle(rig: Rig, state: str, tag: str, steps: int = 3) -> None:
    rig.load(state)
    rig.begin(tag=tag, state=state)
    for _ in range(steps):
        rig.press("")
    rig.end(f"idle_{tag}", "idle", dpos=[0, 0])


def record_dialog(rig: Rig, state: str, tag: str, keys: tuple[str, ...] = DIRS) -> bool:
    """Face each direction and press A; record the first that opens a message box (the interaction is
    *found* by a pixel check on the bottom third; the clips are then verified visually)."""
    for key in keys:
        rig.load(state)
        rig.press(key)
        before = rig.frame()
        rig.begin(tag=tag, state=state, face=key)
        rig.press("A")
        rig.wait(40)
        after = rig.frame()
        h = before.shape[0]
        bottom_changed = float((np.abs(before[2 * h // 3:].astype(int) - after[2 * h // 3:].astype(int)).sum(-1) > 60).mean())
        if bottom_changed > 0.15:
            for _ in range(4):
                rig.press("A", 6, 30)
            rig.end(f"dialog_{tag}_{key.lower()}", "dialog", face=key, bottom_changed=bottom_changed)
            return True
        rig.recording = False
    return False


def record_battle_script(rig: Rig, state: str, tag: str, presses: int = 34, rel: int = 40) -> None:
    """Mash A (FIGHT, first move, text) from a battle state; HP truth per frame comes from RAM."""
    rig.load(state)
    rig.begin(tag=tag, state=state)
    for i in range(presses):
        rig.press("A", 6, 20 if i < 3 else rel)
    rig.end(f"battle_hp_{tag}", "battle_hp")


def record_battle_start(rig: Rig, state: str, tag: str, pattern: tuple[str, ...], max_steps: int = 250) -> bool:
    """Walk ``pattern`` until the RAM battle flag rises; keep ~140 frames before and ~300 after."""
    rig.load(state)
    rig.begin(tag=tag, state=state, pattern=list(pattern))
    rng = np.random.default_rng(7)
    keys: list[str] = []
    for i in range(max_steps):
        if pattern:
            keys.append(pattern[i % len(pattern)])
        else:  # random walk: runs of 1-3 steps in a random direction
            if not keys or i % 3 == 0:
                keys.extend([DIRS[int(rng.integers(4))]] * 3)
            keys.append(keys[-1])
        rig.press(keys[i])
        if rig.in_battle():
            break
    else:
        rig.recording = False
        print(f"  {tag}: no battle in {max_steps} steps")
        return False
    rig.wait(300)
    first = int(np.argmax(np.array(rig.inbattle) > 0))
    rig.trim(first - 140, first + 300)
    rig.end(f"battle_start_{tag}", "battle_start", event=140 if first >= 140 else first)
    return True


def record_menu(rig: Rig, state: str, tag: str, open_key: str = "START", downs: int = 3) -> None:  # noqa: C901
    """Open a menu with ``open_key`` and press DOWN ``downs`` times: the cursor glyph walks down the items."""
    rig.load(state)
    rig.begin(tag=tag, state=state, open_key=open_key)
    rig.press(open_key, 6, 30)
    opened = len(rig.frames) - 1
    for _ in range(downs):
        rig.press("DOWN", 6, 14)
    rig.end(f"menu_{tag}", "menu_touch" if rig.console == "nds" else "menu", opened=opened, downs=downs)


def record_dialog_advance(rig: Rig, state: str, tag: str, presses: int = 6, settle: bool = True) -> None:
    """From a state that already shows a message box: press A and let the text advance."""
    rig.load(state, settle=settle)
    rig.begin(tag=tag, state=state)
    for _ in range(presses):
        rig.press("A", 6, 34)
    rig.end(f"dialog_advance_{tag}", "dialog_advance")


def record_map_change(rig: Rig, state: str, tag: str, max_steps: int = 300, seed: int = 3) -> bool:
    """Random walk (agent cadence) until the RAM map id changes; keep 5 steps before and 5 after."""
    rig.load(state)
    start = rig.cell()[:2]
    rig.begin(tag=tag, state=state)
    rng = np.random.default_rng(seed)
    key = DIRS[int(rng.integers(4))]
    hit = -1
    for i in range(max_steps):
        if i % 3 == 0:
            key = DIRS[int(rng.integers(4))]
        rig.press(key)
        if rig.cell()[:2] != start and hit < 0:
            hit = len(rig.bounds) - 1
        if hit >= 0 and len(rig.bounds) - 1 >= hit + 5:
            break
    if hit < 0:
        rig.recording = False
        print(f"  {tag}: no map change in {max_steps} steps")
        return False
    lo = rig.bounds[max(0, hit - 5)]
    hi = rig.bounds[min(len(rig.bounds) - 1, hit + 5)]
    rig.trim(lo, hi + 1)
    rig.end(f"map_change_{tag}", "map_change", event_step=min(5, hit))
    return True


def walk_set(rig: Rig, state: str, tag: str, transitions: bool = False) -> None:
    want = ("walk", "bump", "map_change") if transitions else ("walk", "bump")
    record_dirs(rig, state, tag, want=want)
    record_idle(rig, state, tag)


# --------------------------------------------------------------------------------------------- per game
def rojo(rig: Rig, only: set[str]) -> None:
    want = lambda k: not only or k in only  # noqa: E731
    if want("walk"):
        walk_set(rig, "rojo_route1.state", "route1")
        walk_set(rig, "rojo_viridian.state", "viridian")
        walk_set(rig, "rojo_pallet2.state", "pallet", transitions=True)
        walk_set(rig, "rojo_start.state", "room", transitions=True)
        for st in ("rojo_pallet2.state", "rojo_start.state", "rojo_viridian.state"):
            record_map_change(rig, st, st.split(".")[0])
    if want("battle"):
        record_battle_script(rig, "r_rival.state", "rival", 36)
        record_battle_script(rig, "rojo_battle_wild1.state", "wild1")
        record_battle_script(rig, "rojo_battle_wild2.state", "wild2")
        record_battle_start(rig, "rojo_route1b.state", "route1", ("UP", "UP", "DOWN", "DOWN"))
    if want("dialog"):
        for st in ("rojo_start.state", "r1.state", "rojo_oakparcel.state"):
            record_dialog(rig, st, st.split(".")[0])
    if want("menu"):
        record_menu(rig, "rojo_route1.state", "route1")


def cristal(rig: Rig, only: set[str]) -> None:
    want = lambda k: not only or k in only  # noqa: E731
    if want("walk"):
        walk_set(rig, "cristal_cherrygrove.state", "cherrygrove", transitions=True)
        walk_set(rig, "cristal_route30.state", "route30")
        walk_set(rig, "cristal_violet2.state", "violet")
        walk_set(rig, "cristal_start.state", "room", transitions=True)
        record_map_change(rig, "cristal_start.state", "cristal_room", max_steps=600, seed=11)  # stairs warp
        for st in ("cristal_cherrygrove.state", "cristal_violet2.state"):
            record_map_change(rig, st, st.split(".")[0])
    if want("battle"):
        record_battle_script(rig, "cristal_battle1.state", "wild1")
        record_battle_script(rig, "cristal_battle2.state", "wild2")
        record_battle_script(rig, "cristal_battle3.state", "wild3")
        record_battle_start(rig, "cristal_route30.state", "route30", (), max_steps=500)
    if want("dialog"):
        for st in ("cristal_starter.state", "cristal_first_battle_won.state"):
            record_dialog_advance(rig, st, st.split(".")[0], settle=False)
        for st in ("cristal_start.state", "c1.state"):
            record_dialog(rig, st, st.split(".")[0])
    if want("menu"):
        record_menu(rig, "cristal_route30.state", "route30")


def firered(rig: Rig, only: set[str]) -> None:
    want = lambda k: not only or k in only  # noqa: E731
    if want("walk"):
        walk_set(rig, "firered_route2.state", "route2")
        walk_set(rig, "firered_route4a.state", "route4a")
        walk_set(rig, "firered_cerulean.state", "cerulean")
        walk_set(rig, "firered_start.state", "lab", transitions=True)
        walk_set(rig, "firered_dungeon.state", "house")
        for st in ("firered_start.state", "firered_cerulean.state", "firered_dungeon.state"):
            record_map_change(rig, st, st.split(".")[0])
    if want("battle"):
        record_battle_script(rig, "firered_battle1.state", "wild1")
        record_battle_script(rig, "firered_battle3.state", "wild3")
        record_battle_script(rig, "firered_trainer.state", "trainer")
        record_battle_start(rig, "firered_route3.state", "route3", (), max_steps=300)
    if want("dialog"):
        for st in ("firered_battle1.state", "firered_trainer.state", "firered_battle3.state"):
            record_dialog_advance(rig, st, st.split(".")[0], settle=False)
        for st in ("firered_start.state", "firered_dungeon.state", "firered_cerulean.state"):
            record_dialog(rig, st, st.split(".")[0])
    if want("menu"):
        record_menu(rig, "firered_route2.state", "route2")


def emerald(rig: Rig, only: set[str]) -> None:
    want = lambda k: not only or k in only  # noqa: E731
    if want("walk"):
        walk_set(rig, "emerald_route101.state", "route101")
        walk_set(rig, "emerald_town.state", "town")
        walk_set(rig, "emerald_route2.state", "route2")
        walk_set(rig, "emerald_start.state", "lab", transitions=True)
        for st in ("emerald_start.state", "emerald_town.state"):
            record_map_change(rig, st, st.split(".")[0])
    if want("battle"):
        record_battle_script(rig, "emerald_battle1.state", "wild1")
        record_battle_script(rig, "emerald_battle3.state", "wild3")
        record_battle_start(rig, "emerald_town.state", "town", (), max_steps=500)
        record_battle_start(rig, "emerald_route2.state", "route2", (), max_steps=500)
    if want("dialog"):
        record_dialog(rig, "emerald_start.state", "emerald_start")
        for st in ("emerald_battle1.state", "emerald_battle3.state"):
            record_dialog_advance(rig, st, st.split(".")[0], settle=False)
    if want("menu"):
        record_menu(rig, "emerald_route101.state", "route101")


def platino(rig: Rig, only: set[str]) -> None:
    want = lambda k: not only or k in only  # noqa: E731
    if want("walk"):
        walk_set(rig, "p20_town.state", "town", transitions=True)
        walk_set(rig, "p01_outside.state", "door", transitions=True)
        walk_set(rig, "p21_route.state", "route")
        for st in ("p01_outside.state", "p20_town.state"):
            record_map_change(rig, st, st.split(".")[0])
    if want("dialog"):
        for st in ("p37_prebattle.state", "p43_wild_menu.state", "p39.state"):
            record_dialog_advance(rig, st, st.split(".")[0])
        record_dialog(rig, "p42_route.state", "p42_route")
    if want("battle"):
        record_battle_script(rig, "p37_prebattle.state", "rival", presses=90, rel=40)
    if want("menu"):
        record_menu(rig, "p21_route.state", "route")


def heartgold(rig: Rig, only: set[str]) -> None:
    want = lambda k: not only or k in only  # noqa: E731
    if want("walk"):
        walk_set(rig, "h07.state", "newbark", transitions=True)
        walk_set(rig, "h09.state", "newbark2", transitions=True)
        walk_set(rig, "h10.state", "lab")
        for st in ("h07.state", "h09.state"):
            record_map_change(rig, st, st.split(".")[0])
    if want("dialog"):
        for st in ("h11.state", "h12.state"):
            record_dialog_advance(rig, st, st.split(".")[0])
    if want("menu"):
        record_menu(rig, "h07.state", "newbark")


def negro(rig: Rig, only: set[str]) -> None:
    """Gen 5 states have no RAM position adapter: an idle clip only (the camera and sprites animate)."""
    record_idle(rig, f"{rig.game}_start.state", "room")


GAMES_ROUTINES: dict[str, Callable[[Rig, set[str]], None]] = {
    "rojo": rojo, "cristal": cristal, "firered": firered, "emerald": emerald, "platino": platino,
    "heartgold": heartgold, "negro": negro, "negro2": negro}


def main() -> None:
    game = sys.argv[1]
    only = set(sys.argv[2:])
    rig = Rig(game)
    try:
        GAMES_ROUTINES[game](rig, only)
    finally:
        rig.close()


if __name__ == "__main__":
    main()
