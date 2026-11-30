"""Tests of the RAM referee (``ares_u.pixel.referee``).

Pure tests decode synthetic bytes (gen3/gen4/gen5 party encryption, BCD money) and run every referee against a
synthetic RAM image.  Native tests load the savestates copied to ``artifacts/pixel/referee_states`` and assert
what was read from the real games; they skip when the ROM, the emulator library or the state is missing.
NDS games run in a subprocess (the DeSmuME library is a singleton per process).
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ares_u.gal.games import GAMES
from ares_u.gen4 import pkm as pkm4
from ares_u.gen4.layout import HEARTGOLD, PLATINO
from ares_u.pixel import referee as ref
from core.bridge.gba_structs import encrypt_party_pokemon

ROOT = Path(__file__).resolve().parents[1]
STATES = ROOT / "artifacts" / "pixel" / "referee_states"


# --------------------------------------------------------------------------------------------- synthetic RAM
class FakeBridge:
    """Sparse byte-addressable memory with the ``read(address, size, bank)`` interface of the gal bridges."""

    def __init__(self) -> None:
        self.mem: dict[int, int] = {}

    def write(self, address: int, data: bytes) -> None:
        for offset, value in enumerate(data):
            self.mem[address + offset] = value

    def read(self, address: int, size: int, bank: int = -1) -> bytes:
        del bank
        return bytes(self.mem.get(address + offset, 0) for offset in range(size))


class FailingBridge:
    def read(self, address: int, size: int, bank: int = -1) -> bytes:
        raise RuntimeError("emulator gone")


def gen3_struct(species: int, level: int, hp: int, max_hp: int, pid: int = 0x12345678) -> bytes:
    data = {"pid": pid, "otid": 0xCAFEBABE, "species": species, "level": level, "hp": hp, "maxHP": max_hp,
            "moves": [33, 0, 0, 0], "pp": [35, 0, 0, 0], "attack": 10, "defense": 10, "speed": 10,
            "spAttack": 10, "spDefense": 10}
    return bytes(encrypt_party_pokemon(data))


def gen4_plain(species: int, level: int, hp: int, max_hp: int, pid: int = 0x5A5A1234) -> bytes:
    plain = bytearray(236)
    struct.pack_into("<I", plain, 0, pid)
    struct.pack_into("<H", plain, 0x08, species)
    struct.pack_into("<HHHH", plain, 0x28, 33, 45, 0, 0)  # a move: plausible() needs a non-zero first move
    plain[0x8C] = level
    struct.pack_into("<HH", plain, 0x8E, hp, max_hp)
    return bytes(plain)


def pk5_encrypt(species: int, level: int, hp: int, max_hp: int, pid: int = 0x00ABCDEF) -> bytes:
    """Build a 220-byte gen5 party struct (box 128 bytes shuffled+encrypted with the checksum, battle 84 bytes)."""
    box = bytearray(128)
    struct.pack_into("<H", box, 0, species)
    battle = bytearray(84)
    battle[0x8C - 0x88] = level
    struct.pack_into("<HH", battle, 0x8E - 0x88, hp, max_hp)
    check = pkm4.checksum(bytes(box))
    shuffled = pkm4.shuffle(bytes(box), pid)
    header = struct.pack("<IHH", pid, 0, check)
    return header + pkm4._crypt(shuffled, check) + pkm4._crypt(bytes(battle), pid)


# --------------------------------------------------------------------------------------------- pure decoders
def test_bcd_decodes_and_rejects_garbage() -> None:
    assert ref.bcd(bytes([0x00, 0x30, 0x00])) == 3000
    assert ref.bcd(bytes([0x99, 0x99, 0x99])) == 999_999
    assert ref.bcd(b"") == 0
    with pytest.raises(ValueError):
        ref.bcd(bytes([0x0A, 0x00, 0x00]))


def test_hp_fraction_edge_cases() -> None:
    assert ref.hp_fraction([], []) == 0.0
    assert ref.hp_fraction([5, 0], [10, 10]) == 0.25
    assert ref.hp_fraction([50], [10]) == 1.0  # clamped


@pytest.mark.parametrize("pid", [0, 1, 0x2000, 0x1234567, 0xFFFFFFFF])
def test_gen3_party_substructure_roundtrip(pid: int) -> None:
    mon = ref.decode_gen3_party_slot(gen3_struct(species=258, level=17, hp=30, max_hp=44, pid=pid))
    assert mon["valid_checksum"]
    assert (mon["species"], mon["level"], mon["hp"], mon["maxHP"]) == (258, 17, 30, 44)


def test_gen3_party_checksum_corruption_is_reported() -> None:
    raw = bytearray(gen3_struct(1, 5, 10, 20))
    raw[40] ^= 0xFF  # inside the encrypted substructures
    assert not ref.decode_gen3_party_slot(bytes(raw))["valid_checksum"]
    with pytest.raises(ValueError):
        ref.decode_gen3_party_slot(bytes(raw[:99]))


def test_gen4_decrypt_matches_synthetic_party() -> None:
    plain = gen4_plain(387, 5, 21, 21)
    mon = pkm4.parse(pkm4.decrypt(pkm4.encrypt(plain)) or b"")
    assert (mon.species, mon.level, mon.hp, mon.max_hp) == (387, 5, 21, 21)


@pytest.mark.parametrize("pid", [0, 0x2000, 0x3E000, 0x7FFFFFFF])
def test_pk5_party_roundtrip_and_checksum(pid: int) -> None:
    raw = pk5_encrypt(498, 5, 21, 21, pid)
    mon = ref.decode_pk5_party(raw)
    assert mon is not None and (mon.species, mon.level, mon.hp, mon.max_hp) == (498, 5, 21, 21)
    bad = bytearray(raw)
    bad[20] ^= 0x55
    assert ref.decode_pk5_party(bytes(bad)) is None
    with pytest.raises(ValueError):
        ref.decode_pk5_party(raw[:219])


def test_snapshot_json_roundtrip_is_hashable_map() -> None:
    snap = ref.RefereeSnapshot("x", (1, 2), 3, 4, False, 0, 0, 0.0, [])
    assert hash(snap.map_id) and json.dumps(snap.to_json())
    assert ref.invalid_snapshot("x", "why").valid is False


# --------------------------------------------------------------------------------------------- synthetic RAM per game
def test_gen1_referee_on_synthetic_wram() -> None:
    r = ref.Gen1Referee()
    ram = FakeBridge()
    a = r.addr
    ram.write(a("wCurMap"), bytes([40]))
    ram.write(a("wYCoord"), bytes([6, 4]))
    ram.write(a("wPlayerMoney"), bytes([0x01, 0x23, 0x45]))
    ram.write(a("wObtainedBadges"), bytes([0b00000101]))
    ram.write(a("wIsInBattle"), bytes([2]))
    ram.write(a("wPartyCount"), bytes([1]))
    ram.write(a("wPartySpecies"), bytes([0xB1, 0xFF]))
    mon = bytearray(44)
    mon[0] = 0xB1
    mon[1:3] = (20).to_bytes(2, "big")
    mon[33] = 7
    mon[34:36] = (40).to_bytes(2, "big")
    ram.write(a("wPartyMons"), bytes(mon))
    snap = r.snapshot(ram)
    assert snap.valid, snap.invalid_reason
    assert (snap.map_id, snap.x, snap.y) == ((0, 40), 4, 6)
    assert snap.in_battle and snap.badges == 2 and snap.money == 12345
    assert snap.party_count == 1 and snap.party_levels == [7] and snap.party_hp_frac == 0.5
    assert r.self_check(ram) == []
    ram.write(a("wPartyCount"), bytes([9]))
    assert not r.snapshot(ram).valid


def test_gen2_referee_on_synthetic_wram() -> None:
    from ares_u.universal import gen2

    r = ref.Gen2Referee()
    ram = FakeBridge()
    s = gen2.SYM
    ram.write(s["wMapGroup"], bytes([26, 1, 9, 8]))  # group, number, y, x
    ram.write(s["wMoney"], (4321).to_bytes(3, "big"))
    ram.write(s["wJohtoBadges"], bytes([0b11, 0b1]))  # wKantoBadges follows
    ram.write(s["wPartyCount"], bytes([2]))
    for slot, (species, level, hp, max_hp) in enumerate(((155, 12, 10, 40), (16, 3, 12, 12))):
        mon = bytearray(48)
        mon[0], mon[31] = species, level
        mon[34:36] = hp.to_bytes(2, "big")
        mon[36:38] = max_hp.to_bytes(2, "big")
        ram.write(s["wPartyMons"] + slot * 48, bytes(mon))
    snap = r.snapshot(ram)
    assert snap.valid, snap.invalid_reason
    assert snap.map_id == (26, 1) and (snap.x, snap.y) == (8, 9)
    assert snap.badges == 3 and snap.money == 4321 and snap.party_levels == [12, 3]
    assert snap.party_hp_frac == pytest.approx(22 / 52)
    assert r.self_check(ram) == []


@pytest.mark.parametrize("game", ["firered", "emerald"])
def test_gen3_referee_on_synthetic_ram(game: str) -> None:
    r = ref.Gen3Referee(game)
    m = r.memory
    ram = FakeBridge()
    sb1, sb2 = 0x02025000, 0x02029000
    ram.write(m.save1_ptr, sb1.to_bytes(4, "little"))
    ram.write(m.save2_ptr, sb2.to_bytes(4, "little"))
    ram.write(sb1, struct.pack("<hhBB", 12, 34, 3, 9))
    key = 0xA5A50F0F
    ram.write(sb2 + m.encryption_key_offset, key.to_bytes(4, "little"))
    ram.write(sb1 + ref._GEN3_MONEY_OFFSET[game], (2500 ^ key).to_bytes(4, "little"))
    flag = ref._GEN3_BADGE_FLAG[game]
    for i in (0, 2, 4):  # badges 1, 3, 5
        address = sb1 + m.flags_offset + (flag + i) // 8
        ram.write(address, bytes([ram.read(address, 1)[0] | 1 << ((flag + i) & 7)]))
    ram.write(m.party_count, bytes([2]))
    ram.write(m.party, gen3_struct(1, 16, 20, 40))
    ram.write(m.party + 100, gen3_struct(16, 4, 10, 10, pid=7))
    ram.write(m.main + 0x439, bytes([2]))
    snap = r.snapshot(ram)
    assert snap.valid, snap.invalid_reason
    assert snap.map_id == (3, 9) and (snap.x, snap.y) == (12, 34)
    assert snap.badges == 3 and snap.money == 2500 and snap.in_battle
    assert snap.party_levels == [16, 4] and snap.party_hp_frac == pytest.approx(30 / 50)
    assert r.self_check(ram) == []


def test_gen3_uninitialised_save_pointer_is_invalid_not_an_exception() -> None:
    snap = ref.Gen3Referee("firered").snapshot(FakeBridge())
    assert not snap.valid and "not initialised" in snap.invalid_reason


@pytest.mark.parametrize("game, layout", [("platino", PLATINO), ("heartgold", HEARTGOLD)])
def test_gen4_referee_on_synthetic_ram(game: str, layout: Any) -> None:
    r = ref.Gen4Referee(game)
    ram = FakeBridge()
    holder = 0x0227E000
    ram.write(layout.base_pointer, holder.to_bytes(4, "little"))
    g = holder + layout.general_offset
    ram.write(g + layout.location, struct.pack("<5i", 415, 0, 4, 10, 0))
    ram.write(g + layout.money, (3000).to_bytes(4, "little"))
    ram.write(g + layout.badges, bytes([0b1011]))
    ram.write(g + layout.party_count, (2).to_bytes(4, "little"))
    ram.write(g + layout.party, pkm4.encrypt(gen4_plain(387, 5, 10, 20)))
    ram.write(g + layout.party + 236, pkm4.encrypt(gen4_plain(152, 7, 30, 30, pid=99)))
    snap = r.snapshot(ram)
    assert snap.valid, snap.invalid_reason
    assert snap.map_id == (415,) and (snap.x, snap.y) == (4, 10)
    assert snap.badges == 3 and snap.money == 3000
    assert snap.party_levels == [5, 7] and snap.party_hp_frac == pytest.approx(40 / 50)
    if game == "heartgold":
        assert "in_battle" in snap.unverified  # no battle indicator found for HeartGold
    else:
        assert not snap.in_battle
        ram.write(ref.GEN4_BATTLE_POINTER["platino"], (0x022CE8E8).to_bytes(4, "little"))
        assert r.snapshot(ram).in_battle
    assert r.self_check(ram) == []


def test_gen4_bad_party_checksum_marks_invalid() -> None:
    ram = FakeBridge()
    holder = 0x0227E000
    ram.write(PLATINO.base_pointer, holder.to_bytes(4, "little"))
    g = holder + PLATINO.general_offset
    ram.write(g + PLATINO.location, struct.pack("<5i", 1, 0, 1, 1, 0))
    ram.write(g + PLATINO.party_count, (1).to_bytes(4, "little"))
    ram.write(g + PLATINO.party, b"\x01" * 236)
    snap = ref.Gen4Referee("platino").snapshot(ram)
    assert not snap.valid and "checksum" in snap.invalid_reason


@pytest.mark.parametrize("game", ["negro", "negro2"])
def test_gen5_referee_on_synthetic_ram(game: str) -> None:
    r = ref.Gen5Referee(game)
    lay = r.layout
    ram = FakeBridge()
    obj, payload, save, loc = 0x0221B598, 0x0221B5FC, 0x0221BB6C, 0x0224F7B8
    for address, value in ((lay.save_obj_ptr, obj), (lay.save_obj_alt, obj), (obj + 0x10, payload),
                           (payload + 0x34, save), (lay.loc_root, loc), (loc, obj),
                           (loc + ref.LOC_SAVE_POS, save + ref.SAVE_POSITION)):
        ram.write(address, value.to_bytes(4, "little"))
    ram.write(loc + ref.LOC_MAP, struct.pack("<4I", 391, 5 << 16 | 0x8000, 0, 6 << 16 | 0x8000))
    ram.write(save + ref.SAVE_TRAINER + 4, "AAAA".encode("utf-16le") + b"\xff\xff")
    ram.write(save + lay.misc_block, struct.pack("<IB", 3000, 0b11))
    ram.write(save + ref.SAVE_PARTY, struct.pack("<II", 6, 1) + pk5_encrypt(498, 5, 11, 21))
    snap = r.snapshot(ram)
    assert snap.valid, snap.invalid_reason
    assert snap.map_id == (391,) and (snap.x, snap.y) == (5, 6) and snap.money == 3000
    assert snap.party_levels == [5] and snap.party_hp_frac == pytest.approx(11 / 21)
    assert snap.badges == 2 and "badges" in snap.unverified
    assert r.self_check(ram) == []
    ram.write(lay.loc_root, (0xF7F22006).to_bytes(4, "little"))  # overlay overwritten (battle): save-block fallback
    ram.write(save + ref.SAVE_POSITION + 4, struct.pack("<I", 0xFFFF0187))
    ram.write(save + ref.SAVE_POSITION + 0x10, struct.pack("<I", 4 << 16))
    ram.write(save + ref.SAVE_POSITION + 0x18, struct.pack("<I", 8 << 16))
    fallback = r.snapshot(ram)
    assert fallback.valid and fallback.map_id == (0x187,) and (fallback.x, fallback.y) == (4, 8)
    assert fallback.extra["position_source"] == "save_block" and "x" in fallback.unverified
    ram.write(lay.save_obj_alt, (0).to_bytes(4, "little"))
    assert not r.snapshot(ram).valid


def test_failing_bridge_gives_invalid_snapshot_for_every_game() -> None:
    for game in ref.GAME_KEYS:
        snap = ref.referee_for(game).snapshot(FailingBridge())
        assert not snap.valid and snap.invalid_reason, game
        assert ref.referee_for(game).self_check(FailingBridge())


def test_bridge_without_read_methods_is_rejected_cleanly() -> None:
    snap = ref.referee_for("rojo").snapshot(object())
    assert not snap.valid


def test_registry_covers_every_game_and_implements_protocol() -> None:
    assert set(ref.GAME_KEYS) == set(GAMES)
    for game in ref.GAME_KEYS:
        referee = ref.referee_for(game)
        assert isinstance(referee, ref.Referee) and referee.game == game
    with pytest.raises(ValueError):
        ref.referee_for("nope")


def test_self_check_flags_implausible_values() -> None:
    class Weird(ref._BaseReferee):
        game = "x"

        def _read(self, mem: ref.Mem) -> ref.RefereeSnapshot:
            return ref.RefereeSnapshot("x", (), 0, 0, False, 12, 9, 1.5, [1], money=2_000_000)

    problems = Weird().self_check(FakeBridge())
    assert any("badges" in p for p in problems) and any("party_count" in p for p in problems)
    assert any("hp_frac" in p for p in problems) and any("money" in p for p in problems)
    assert any("map_id" in p for p in problems)


# --------------------------------------------------------------------------------------------- native savestates
def _eval_in_process(game: str, names: list[str]) -> list[dict[str, Any]]:
    spec = GAMES[game]
    if not spec.rom.exists():
        pytest.skip(f"ROM missing: {spec.rom}")
    states = [str(STATES / name) for name in names]
    missing = [s for s in states if not Path(s).exists()]
    if missing:
        pytest.skip(f"savestate missing: {missing[0]}")
    if game in ("firered", "emerald"):
        from ares_u.nav.env import DEFAULT_DLL

        if not DEFAULT_DLL.exists():
            pytest.skip("native mGBA shim missing")
    else:
        from ares_u.gal.backends import MULTI_DLL

        if spec.console != "nds" and not MULTI_DLL.exists():
            pytest.skip("multi-console mGBA shim missing")
    try:
        return ref.evaluate_states(game, states)
    except (FileNotFoundError, ImportError) as error:
        pytest.skip(f"emulator unavailable: {error}")


def _eval_nds(game: str, names: list[str]) -> list[dict[str, Any]]:
    spec = GAMES[game]
    if not spec.rom.exists():
        pytest.skip(f"ROM missing: {spec.rom}")
    states = [str(STATES / name) for name in names]
    missing = [s for s in states if not Path(s).exists()]
    if missing:
        pytest.skip(f"savestate missing: {missing[0]}")
    try:
        import desmume  # noqa: F401
    except ImportError:
        pytest.skip("py-desmume not installed")
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    done = subprocess.run([sys.executable, "-m", "ares_u.pixel.referee", "--game", game, *states], cwd=ROOT,
                          env=env, capture_output=True, text=True, timeout=300)
    items = [json.loads(line[2:]) for line in done.stdout.splitlines() if line.startswith("@@")]
    assert len(items) == len(states), done.stderr[-2000:]
    return items


def _snap(item: dict[str, Any]) -> dict[str, Any]:
    snapshot: dict[str, Any] = item["snapshot"]
    return snapshot


def _plausible(item: dict[str, Any], allow_invalid: bool = False) -> None:
    s = _snap(item)
    if not allow_invalid:
        assert s["valid"], (item["state"], s["invalid_reason"])
        assert item["problems"] == []
    assert 0 <= s["badges"] <= 8
    assert 0 <= s["party_count"] <= 6 and len(s["party_levels"]) == s["party_count"]
    assert 0.0 <= s["party_hp_frac"] <= 1.0
    assert isinstance(s["in_battle"], bool)
    hash(tuple(s["map_id"]))


# (state, map_id, x, y, in_battle, badges, party_levels, money)
ROJO = [
    ("rojo_start.state", (0, 38), 3, 6, False, 0, [], 3000),
    ("rojo_rival_battle.state", (0, 40), 4, 6, True, 0, [5], 3000),
    ("rojo_boulder_badge.state", (0, 43), 2, 5, False, 1, [27], 1352),
    ("rojo_wild_battle_1badge.state", (0, 59), 24, 7, True, 1, [37, 5], 2198),
]
CRISTAL = [
    ("cristal_start.state", (24, 7), 3, 3, False, 0, [], 3000),
    ("cristal_starter.state", (24, 5), 7, 4, False, 0, [5], 3000),
    ("cristal_zephyr_badge.state", (10, 7), 4, 1, False, 1, [14], 2693),
    ("cristal_wild_battle.state", (26, 1), 19, 19, True, 0, [16], 1650),
    ("cristal_trainer_battle_1badge.state", (3, 37), 5, 6, True, 1, [23, 5], 1612),
]


@pytest.mark.native
@pytest.mark.parametrize("game, table", [("rojo", ROJO), ("cristal", CRISTAL)])
def test_native_gb_states(game: str, table: list[tuple[Any, ...]]) -> None:
    items = _eval_in_process(game, [row[0] for row in table])
    for item, (_, map_id, x, y, battle, badges, levels, money) in zip(items, table):
        _plausible(item)
        s = _snap(item)
        assert (tuple(s["map_id"]), s["x"], s["y"]) == (map_id, x, y), item["state"]
        assert (s["in_battle"], s["badges"], s["party_levels"], s["money"]) == (battle, badges, levels, money)
        if battle:
            assert s["player_controllable"] is False


GEN3 = {
    "firered": [
        ("firered_start.state", (4, 3), 6, 8, False, 0, [6], 3080),
        ("firered_2badges_overworld.state", (7, 5), 8, 7, False, 2, [53, 6, 13], 12788),
        ("firered_trainer_battle_3badges.state", (10, 14), 10, 2, True, 3, [35, 3, 9], 14404),
        ("firered_wild_battle_4badges.state", (1, 93), 11, 15, True, 4, [45, 6, 3, 4, 4, 12], 31340),
    ],
    "emerald": [
        ("emerald_start.state", (1, 4), 6, 5, False, 0, [5], 3000),
        ("emerald_wild_battle_1badge.state", (0, 19), 21, 55, True, 1, [23, 5, 4, 4, 3, 8], 858),
        ("emerald_5badges_overworld.state", (0, 0), 15, 9, False, 5, [38, 14, 13, 13, 13, 17], 10494),
    ],
}


@pytest.mark.native
@pytest.mark.parametrize("game", ["firered", "emerald"])
def test_native_gen3_states(game: str) -> None:
    table = GEN3[game]
    items = _eval_in_process(game, [row[0] for row in table])
    for item, (_, map_id, x, y, battle, badges, levels, money) in zip(items, table):
        _plausible(item)
        s = _snap(item)
        assert (tuple(s["map_id"]), s["x"], s["y"]) == (map_id, x, y), item["state"]
        assert (s["in_battle"], s["badges"], s["party_levels"], s["money"]) == (battle, badges, levels, money)
        if battle:
            assert s["player_controllable"] is False
    trainer = [it for it in items if "trainer_battle" in it["state"]]
    assert all(_snap(it)["extra"]["trainer_battle"] for it in trainer)


@pytest.mark.native
def test_native_gen3_uninitialised_boot_state_is_invalid() -> None:
    (item,) = _eval_in_process("firered", ["firered_boot_uninitialised.state"])
    assert not _snap(item)["valid"]
    _plausible(item, allow_invalid=True)


NDS = {
    "platino": [
        ("platino_start.state", (415,), 4, 10, False, 0, [], 3000),
        ("platino_turtwig_pick.state", (342,), 113, 854, False, 0, [5], 3000),
        ("platino_route201.state", (342,), 110, 863, False, 0, [6], 3500),
        ("platino_wild_battle.state", (311,), 51, 44, True, 0, [6], 3500),
    ],
    "heartgold": [
        ("heartgold_start.state", (64,), 6, 6, False, 0, [], 3000),
        ("heartgold_chikorita_pick.state", (61,), 8, 5, False, 0, [5], 3000),
    ],
    "negro": [
        ("negro_start.state", (391,), 5, 6, False, 0, [], 3000),
        ("negro_tepig_party.state", (391,), 5, 7, False, 0, [5], 3000),
        ("negro_rival_battle_menu.state", (391,), 5, 6, True, 0, [5], 3000),
        ("negro_after_rival_battle.state", (391,), 4, 6, False, 0, [5], 3500),
    ],
    "negro2": [
        ("negro2_start.state", (428,), 14, 3, False, 0, [], 3000),
        ("negro2_aspertia_outdoors.state", (427,), 37, 765, False, 0, [], 3000),
        ("negro2_house_431.state", (431,), 1, 1, False, 0, [], 3000),
    ],
}


@pytest.mark.native
@pytest.mark.parametrize("game", ["platino", "heartgold", "negro", "negro2"])
def test_native_nds_states(game: str) -> None:
    table = NDS[game]
    items = _eval_nds(game, [row[0] for row in table])
    for item, (_, map_id, x, y, battle, badges, levels, money) in zip(items, table):
        _plausible(item)
        s = _snap(item)
        assert (tuple(s["map_id"]), s["x"], s["y"]) == (map_id, x, y), item["state"]
        assert (s["badges"], s["party_levels"], s["money"]) == (badges, levels, money)
        if "in_battle" not in s["unverified"]:
            assert s["in_battle"] is battle, item["state"]


@pytest.mark.native
def test_native_gen5_party_hp_after_battle_and_battle_fallback_position() -> None:
    items = _eval_nds("negro", ["negro_after_rival_battle.state", "negro_rival_battle_anim.state"])
    after, battle = (_snap(i) for i in items)
    assert after["party_levels"] == [5] and after["party_hp_frac"] == pytest.approx(11 / 21)  # Tepig 11/21
    assert after["extra"]["party_species"] == [498] and after["extra"]["position_source"] == "field_object"
    assert battle["in_battle"] and battle["extra"]["position_source"] == "save_block"
    assert tuple(battle["map_id"]) == (391,)
