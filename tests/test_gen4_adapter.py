"""Gen 4 adapter + play-loop logic, on a real RAM fixture (Platino rival battle, TURTWIG vs CHIMCHAR)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ares_u.gen4.adapter import (BATTLE_MON, Gen4Adapter, find_battlers, move_view, parse_battler, species_info)
from ares_u.gen4.layout import PLATINO, RAM_START
from ares_u.gen4.pkm import PARTY_SIZE, decrypt, parse
from ares_u.gen4.play import Explorer, textbox_visible

FIXTURE = Path(__file__).resolve().parents[1] / "artifacts" / "gen4" / "fixture_rival_battle.bin"
pytestmark = pytest.mark.skipif(not FIXTURE.exists(), reason="Gen 4 RAM fixture missing")


def _fixture() -> tuple[bytes, bytes]:
    blob = FIXTURE.read_bytes()
    return blob[:PARTY_SIZE], blob[PARTY_SIZE:PARTY_SIZE + 2 * BATTLE_MON.size]


class FakeBridge:
    """Sparse RAM image: save pointer, party and the two BattleMon structs at their real addresses."""

    def __init__(self) -> None:
        party, battlers = _fixture()
        self.ram_img = bytearray(0x400000)
        holder = 0x0227E498
        self.put(PLATINO.base_pointer, holder.to_bytes(4, "little"))
        general = holder + PLATINO.general_offset
        self.put(general + PLATINO.party_count, (1).to_bytes(4, "little"))
        self.put(general + PLATINO.party, party)
        self.put(general + PLATINO.location, np.array([342, 1, 110, 857, 1], "<i4").tobytes())
        self.put(general + PLATINO.badges, bytes([0b101]))
        self.put(0x022C5A50, battlers)

    def put(self, address: int, data: bytes) -> None:
        self.ram_img[address - RAM_START:address - RAM_START + len(data)] = data

    def read(self, address: int, size: int) -> bytes:
        return bytes(self.ram_img[address - RAM_START:address - RAM_START + size])

    def ram(self) -> Any:
        return np.frombuffer(bytes(self.ram_img), dtype=np.uint8)


def test_battlemon_layout_on_real_struct() -> None:
    _, battlers = _fixture()
    me = parse_battler(battlers[:BATTLE_MON.size])
    enemy = parse_battler(battlers[BATTLE_MON.size:])
    assert (me.species, me.level, me.hp, me.max_hp) == (387, 5, 18, 21)
    assert me.moves[:2] == (33, 110) and me.pp[:2] == (30, 40)
    assert me.stages["def"] == -4 and me.types == ("grass",)
    assert (enemy.species, enemy.level, enemy.hp, enemy.max_hp, enemy.types) == (390, 5, 0, 19, ("fire",))
    assert enemy.moves[:2] == (10, 43)
    assert me.plausible() and enemy.plausible()


def test_find_battlers_by_party_signature() -> None:
    party_raw, battlers = _fixture()
    party = [parse(decrypt(party_raw) or b"")]
    ram = bytes(1000) + battlers + bytes(1000)
    found = find_battlers(ram, party, base=0x02300000)
    assert found is not None
    assert found[0].address == 0x02300000 + 1000 and found[1].species == 390
    assert find_battlers(bytes(4000), party) is None


def test_adapter_reads_save_block_and_builds_view() -> None:
    adapter = Gen4Adapter(FakeBridge(), "platino")
    p = adapter.player()
    assert (p.map_id, p.x, p.z) == (342, 110, 857)
    assert adapter.badges() == 2
    party = adapter.party()
    assert [(m.species, m.level) for m in party] == [(387, 5)]
    state = adapter.battle(party)
    assert state is not None and state.me.address == 0x022C5A50
    view = adapter.to_battle_view(state, party)
    assert view.generation == 4 and view.me.species == "TURTWIG"
    assert [m.name for m in view.me.moves] == ["TACKLE", "WITHDRAW"]
    assert view.me.moves[1].category == "status" and view.me.moves[1].type == "water"
    assert view.enemy.stats is None and view.enemy.moves == []  # honest: nothing revealed yet
    assert view.enemy.types == ("fire",) and view.enemy.hp == 0


def test_dex_lookups() -> None:
    assert species_info(390) == ("CHIMCHAR", ("fire",))
    assert move_view(33, 30).power == 35 and move_view(33, 30).gen3_move_id == 33
    assert move_view(400, 5).gen3_move_id is None  # Gen-4-only move


def test_explorer_prefers_fresh_tiles_and_bfs_to_frontier() -> None:
    ex = Explorer()
    start = (1, 0, 0)
    ex.see(start)
    ex.result(start, "up", start)  # blocked
    assert ex.choose(start) != "up"
    # corridor 0..3 on x, all visited, frontier only beyond tile 3
    for x in range(4):
        ex.see((1, x, 0))
        for d in ("up", "down"):
            ex.blocked.add(((1, x, 0), d))
        if x < 3:
            ex.result((1, x, 0), "right", (1, x + 1, 0))
            ex.result((1, x + 1, 0), "left", (1, x, 0))
    ex.blocked.add(((1, 0, 0), "left"))
    assert ex.path_to_frontier((1, 0, 0)) == ["right", "right", "right"]
    ex.result((1, 3, 0), "right", (2, 5, 5))
    assert ((1, 3, 0), (2, 5, 5)) in ex.warps


def test_textbox_detector() -> None:
    top = np.zeros((192, 256, 3), np.uint8)
    top[:, :] = (80, 200, 90)
    assert not textbox_visible(top)
    top[150:185, 8:248] = 248
    assert textbox_visible(top)


def test_main_menu_detector() -> None:
    from ares_u.gen4.play import main_menu_visible

    bottom = np.full((192, 256, 3), 230, np.uint8)
    assert not main_menu_visible(bottom)
    bottom[40:140, 30:226] = (220, 60, 60)  # big red FIGHT button
    assert main_menu_visible(bottom)


def test_explorer_leaves_exhausted_map_through_known_warp() -> None:
    ex = Explorer()
    a, b = (5, 0, 0), (5, 1, 0)
    for t in (a, b):
        ex.see(t)
        for d in ("up", "down"):
            ex.blocked.add((t, d))
    ex.blocked.add((a, "left"))
    ex.result(a, "right", b)
    ex.result(b, "left", a)
    ex.result(b, "right", (7, 3, 3))  # door to map 7
    ex.rng.seed(0)
    assert ex.path_to_frontier(a) == []
    assert ex.path_to_warp(a) in (["right", "right"], ["up"], ["down"], ["left"], ["right"])
    paths = {tuple(ex.path_to_warp(a)) for _ in range(20)}
    assert ("right", "right") in paths
