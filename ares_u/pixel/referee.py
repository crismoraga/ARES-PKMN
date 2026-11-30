"""Objective progress REFEREE for the pixel-only Pokemon agent.

The agent sees only pixels and presses only buttons.  The referee is the opposite side of that wall: it reads
the emulator's RAM (through the bridge objects of :mod:`ares_u.gal` / :mod:`core.bridge`) and reports measurable
progress.  Its output must never reach the agent during play; it is logged for evaluation only.

One :class:`Referee` per game key (``rojo`` gen1, ``cristal`` gen2, ``firered``/``emerald`` gen3,
``platino``/``heartgold`` gen4, ``negro``/``negro2`` gen5).  ``referee_for(key).snapshot(bridge)`` returns a
:class:`RefereeSnapshot`; ``self_check(bridge)`` returns a list of problems (empty list = plausible).

The bridge only has to offer one of ``read_memory(address, size)`` (``core.bridge.ffi_mgba``) or
``read(address, size, bank=-1)`` (``ares_u.gal`` bridges); ``referee_handle(env)`` of ``ares_u.pixel.env`` gives
the raw bridge.  Nothing here writes memory.

Address provenance (see each class): gen1/gen2 constants are imported from ``ares_u.universal.gen1/gen2``
(pokered/pokecrystal symbols, shift-checked on the Spanish ROMs), gen3 from ``core.bridge.ffi_mgba`` (pinned
pret symbol maps) plus the flag/money offsets of ``core.orchestrator``/``core.shopping``, gen4 from
``ares_u.gen4.layout`` (static pointer + PKHeX save layout, verified on the Spanish ROMs).
"""
from __future__ import annotations

import struct
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable

from ares_u.gen4 import pkm as pkm4
from ares_u.gen4.layout import PARTY_SIZE as GEN4_PARTY_SIZE
from ares_u.gen4.layout import RAM_END as NDS_RAM_END
from ares_u.gen4.layout import RAM_START as NDS_RAM_START
from ares_u.gen4.layout import Gen4Layout, layout as gen4_layout
from ares_u.universal import gen1 as g1
from ares_u.universal import gen2 as g2
from core.bridge.ffi_mgba import EMERALD_MEMORY, FIRERED_MEMORY, GameMemoryMap
from core.bridge.gba_structs import PartyPokemonStruct, decrypt_party_pokemon

GAME_KEYS: tuple[str, ...] = ("rojo", "cristal", "firered", "emerald", "platino", "heartgold", "negro", "negro2")


# --------------------------------------------------------------------------------------------- data model
@dataclass(frozen=True)
class RefereeSnapshot:
    """One RAM reading.  Fields listed in ``unverified`` carry a best-effort value that must not be scored."""

    game: str
    map_id: tuple[int, ...]            # hashable; gen1 (0, map), gen2/gen3 (group, number), gen4/5 (zone/map id,)
    x: int
    y: int
    in_battle: bool
    badges: int                        # count of badges held (gen2: Johto + Kanto)
    party_count: int
    party_hp_frac: float               # sum(hp) / sum(max_hp) over the party, 0.0 for an empty party
    party_levels: list[int]
    money: int | None = None
    player_controllable: bool | None = None   # best effort; None = not measurable for this game
    valid: bool = True                 # sanity checks passed
    invalid_reason: str = ""
    unverified: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["map_id"] = list(self.map_id)
        out["unverified"] = list(self.unverified)
        return out


def invalid_snapshot(game: str, reason: str, **extra: Any) -> RefereeSnapshot:
    return RefereeSnapshot(game=game, map_id=(), x=0, y=0, in_battle=False, badges=0, party_count=0,
                           party_hp_frac=0.0, party_levels=[], money=None, player_controllable=None, valid=False,
                           invalid_reason=reason, extra=dict(extra))


@runtime_checkable
class Referee(Protocol):
    """Reads objective progress from emulator RAM; never writes."""

    game: str

    def snapshot(self, bridge: Any) -> RefereeSnapshot: ...

    def self_check(self, bridge: Any) -> list[str]: ...


# --------------------------------------------------------------------------------------------- helpers
class Mem:
    """Uniform read access over ``read_memory(addr, size)`` and ``read(addr, size, bank)`` bridges."""

    def __init__(self, bridge: Any) -> None:
        self._bridge = bridge
        self._read_memory = getattr(bridge, "read_memory", None)
        if self._read_memory is None and not hasattr(bridge, "read"):
            raise TypeError(f"{type(bridge).__name__} has neither read_memory nor read")

    def read(self, address: int, size: int, bank: int = -1) -> bytes:
        if self._read_memory is not None:
            return bytes(self._read_memory(address, size))
        return bytes(self._bridge.read(address, size, bank))

    def u8(self, address: int, bank: int = -1) -> int:
        return self.read(address, 1, bank)[0]

    def u16(self, address: int, bank: int = -1) -> int:
        return int.from_bytes(self.read(address, 2, bank), "little")

    def u32(self, address: int, bank: int = -1) -> int:
        return int.from_bytes(self.read(address, 4, bank), "little")


def bcd(data: bytes) -> int:
    """Packed BCD (two digits per byte, big endian) to int; raises ValueError on a non-decimal nibble."""
    value = 0
    for byte in data:
        hi, lo = byte >> 4, byte & 0xF
        if hi > 9 or lo > 9:
            raise ValueError(f"not BCD: {data.hex()}")
        value = value * 100 + hi * 10 + lo
    return value


def popcount(value: int) -> int:
    return bin(value).count("1")


def hp_fraction(hps: list[int], max_hps: list[int]) -> float:
    total = sum(max_hps)
    return min(1.0, max(0.0, sum(hps) / total)) if total > 0 else 0.0


@dataclass(frozen=True)
class _Mon:
    species: int
    level: int
    hp: int
    max_hp: int


def _mons_ok(mons: list[_Mon], max_species: int, problems: list[str]) -> None:
    for slot, mon in enumerate(mons):
        if not 1 <= mon.species <= max_species:
            problems.append(f"slot {slot}: species {mon.species} out of range")
        if not 1 <= mon.level <= 100:
            problems.append(f"slot {slot}: level {mon.level} out of range")
        if not 0 <= mon.hp <= mon.max_hp or mon.max_hp <= 0:
            problems.append(f"slot {slot}: hp {mon.hp}/{mon.max_hp} inconsistent")


def _summary(mons: list[_Mon]) -> tuple[float, list[int]]:
    return hp_fraction([m.hp for m in mons], [m.max_hp for m in mons]), [m.level for m in mons]


class _BaseReferee:
    """``snapshot`` wraps ``_read`` so that any bridge/RAM error yields an invalid snapshot, never an exception."""

    game = ""
    max_species = 493

    def _read(self, mem: Mem) -> RefereeSnapshot:
        raise NotImplementedError

    def snapshot(self, bridge: Any) -> RefereeSnapshot:
        try:
            return self._read(Mem(bridge))
        except (ValueError, RuntimeError, OSError, IndexError, struct.error, TypeError) as error:
            return invalid_snapshot(self.game, f"{type(error).__name__}: {error}")

    def self_check(self, bridge: Any) -> list[str]:
        """Problems found on the bridge's current state (empty list: every field plausible)."""
        snap = self.snapshot(bridge)
        if not snap.valid:
            return [f"invalid snapshot: {snap.invalid_reason}"]
        problems: list[str] = []
        if not 0 <= snap.badges <= 16 or (snap.badges > 8 and snap.game not in ("cristal",)):
            problems.append(f"badges {snap.badges}")
        if not 0 <= snap.party_count <= 6:
            problems.append(f"party_count {snap.party_count}")
        if len(snap.party_levels) != snap.party_count:
            problems.append("party_levels length differs from party_count")
        if not 0.0 <= snap.party_hp_frac <= 1.0:
            problems.append(f"party_hp_frac {snap.party_hp_frac}")
        if snap.money is not None and not 0 <= snap.money <= 999_999:
            problems.append(f"money {snap.money}")
        if not snap.map_id:
            problems.append("empty map_id")
        try:
            hash(snap.map_id)
        except TypeError:
            problems.append("map_id not hashable")
        return problems


# --------------------------------------------------------------------------------------------- gen 1
class Gen1Referee(_BaseReferee):
    """Pokemon Rojo (ES, gen1).  ``ares_u.universal.gen1.SYM`` addresses (pokered symbols; every symbol from
    $CF00 on is 5 bytes later in the Spanish ROM, ``SHIFT_FROM``).  Verified on the Rojo savestates."""

    game = "rojo"
    max_species = 190  # internal index space (pokered), not the national dex number
    shift = 5

    def addr(self, symbol: str) -> int:
        address = g1.SYM[symbol]
        return address + self.shift if address >= g1.SHIFT_FROM else address

    def _read(self, mem: Mem) -> RefereeSnapshot:
        a = self.addr
        cur_map, y, x = mem.u8(a("wCurMap")), mem.u8(a("wYCoord")), mem.u8(a("wXCoord"))
        battle_kind = mem.u8(a("wIsInBattle"))
        count = mem.u8(a("wPartyCount"))
        problems: list[str] = []
        if count > 6:
            return invalid_snapshot(self.game, f"party count {count} > 6")
        species_list = mem.read(a("wPartySpecies"), 7)
        if species_list[count] != 0xFF:
            problems.append("party species list not 0xFF-terminated")
        raw = mem.read(a("wPartyMons"), g1.PARTY_MON_SIZE * count) if count else b""
        mons = []
        for slot in range(count):
            chunk = raw[slot * g1.PARTY_MON_SIZE:(slot + 1) * g1.PARTY_MON_SIZE]
            mons.append(_Mon(chunk[0], chunk[33], int.from_bytes(chunk[1:3], "big"),
                             int.from_bytes(chunk[34:36], "big")))
            if chunk[0] != species_list[slot]:
                problems.append(f"slot {slot}: struct species {chunk[0]} != list {species_list[slot]}")
        _mons_ok(mons, self.max_species, problems)
        try:
            money: int | None = bcd(mem.read(a("wPlayerMoney"), 3))
        except ValueError as error:
            money = None
            problems.append(str(error))
        if battle_kind not in (0, 1, 2, 0xFF):
            problems.append(f"wIsInBattle={battle_kind}")
        in_battle = battle_kind in (1, 2)
        controllable = (not in_battle and not self._joy_locked(mem) and not self._dialog_open(mem, a("wTileMap")))
        frac, levels = _summary(mons)
        return RefereeSnapshot(
            game=self.game, map_id=(0, cur_map), x=x, y=y, in_battle=in_battle,
            badges=popcount(mem.u8(a("wObtainedBadges"))), party_count=count, party_hp_frac=frac,
            party_levels=levels, money=money, player_controllable=controllable, valid=not problems,
            invalid_reason="; ".join(problems),
            extra={"battle_kind": {1: "wild", 2: "trainer"}.get(battle_kind, ""),
                   "party_species": [m.species for m in mons]})

    @staticmethod
    def _joy_locked(mem: Mem) -> bool:
        # wJoyIgnore / wSimulatedJoypadStatesIndex sit below the shifted block (unshifted addresses).
        return bool(mem.u8(g1.SYM["wJoyIgnore"]) & 0xF3) or mem.u8(g1.SYM["wSimulatedJoypadStatesIndex"]) > 0

    @staticmethod
    def _dialog_open(mem: Mem, tilemap: int) -> bool:
        """The text-box frame occupies the bottom rows of the 20x18 tile map (corner tiles $79 / $7E)."""
        return (mem.u8(tilemap + 12 * 20), mem.u8(tilemap + 17 * 20 + 19)) == (0x79, 0x7E)


# --------------------------------------------------------------------------------------------- gen 2
class Gen2Referee(_BaseReferee):
    """Pokemon Cristal (ES, gen2).  ``ares_u.universal.gen2.SYM`` (pokecrystal; the Spanish ROM keeps the US
    addresses).  WRAM at $D000+ is read as bank 1.  Verified on the Cristal savestates."""

    game = "cristal"
    max_species = 251

    @staticmethod
    def _read_sym(mem: Mem, symbol: str, size: int = 1, offset: int = 0) -> bytes:
        address = g2.SYM[symbol] + offset
        return mem.read(address, size, 1 if address >= 0xD000 else -1)

    def _read(self, mem: Mem) -> RefereeSnapshot:
        def sym(symbol: str, size: int = 1) -> bytes:
            return self._read_sym(mem, symbol, size)

        group, number, y, x = sym("wMapGroup", 4)
        mode = sym("wBattleMode")[0]
        count = sym("wPartyCount")[0]
        if count > 6:
            return invalid_snapshot(self.game, f"party count {count} > 6")
        problems: list[str] = []
        raw = sym("wPartyMons", g2.PARTY_MON_SIZE * count) if count else b""
        mons = []
        for slot in range(count):
            chunk = raw[slot * g2.PARTY_MON_SIZE:(slot + 1) * g2.PARTY_MON_SIZE]
            mons.append(_Mon(chunk[0], chunk[31], int.from_bytes(chunk[34:36], "big"),
                             int.from_bytes(chunk[36:38], "big")))
        _mons_ok(mons, self.max_species, problems)
        try:
            money: int | None = int.from_bytes(sym("wMoney", 3), "big")
        except ValueError:  # pragma: no cover - int.from_bytes cannot fail on bytes
            money = None
        if money is not None and money > 999_999:
            problems.append(f"money {money}")
            money = None
        if mode > 2:
            problems.append(f"wBattleMode={mode}")
        in_battle = mode in (1, 2)
        tilemap = g2.SYM["wTilemap"]
        dialog = (mem.u8(tilemap + 12 * 20), mem.u8(tilemap + 17 * 20 + 19)) == (0x79, 0x7E)
        frac, levels = _summary(mons)
        return RefereeSnapshot(
            game=self.game, map_id=(group, number), x=x, y=y, in_battle=in_battle,
            badges=popcount(sym("wJohtoBadges")[0]) + popcount(sym("wKantoBadges")[0]), party_count=count,
            party_hp_frac=frac, party_levels=levels, money=money,
            player_controllable=(not in_battle and not dialog), valid=not problems,
            invalid_reason="; ".join(problems),
            extra={"battle_kind": {1: "wild", 2: "trainer"}.get(mode, ""), "party_species": [m.species for m in mons]})


# --------------------------------------------------------------------------------------------- gen 3
_GEN3_BADGE_FLAG = {"firered": 0x820, "emerald": 0x867}          # core.orchestrator.native_completion_evidence
_GEN3_MONEY_OFFSET = {"firered": 0x290, "emerald": 0x490}        # core.shopping / core.telemetry
_GEN3_LOCK_ADDRESS = {"firered": 0x03000F9C, "emerald": 0x03000F2C}  # core.bridge.ffi_mgba.is_hardware_ready
GEN3_PARTY_STRUCT = 100


def decode_gen3_party_slot(raw: bytes) -> dict[str, Any]:
    """Decrypt one 100-byte party struct (substructure order by PID % 24, XOR key PID ^ OTID)."""
    if len(raw) != GEN3_PARTY_STRUCT:
        raise ValueError(f"gen3 party struct is {GEN3_PARTY_STRUCT} bytes, got {len(raw)}")
    return decrypt_party_pokemon(PartyPokemonStruct.from_buffer_copy(raw))


class Gen3Referee(_BaseReferee):
    """FireRed / Emerald (USA).  Pinned pret symbol maps from ``core.bridge.ffi_mgba`` (``FIRERED_MEMORY`` /
    ``EMERALD_MEMORY``); SaveBlock1 (x, y, map group/num, flags, money) is reached through the
    ``gSaveBlock1Ptr`` pointer, money is XOR-ed with the SaveBlock2 encryption key.  Verified on the campaign
    savestates (native bridge)."""

    max_species = 411

    def __init__(self, game: str) -> None:
        if game not in _GEN3_BADGE_FLAG:
            raise ValueError(f"not a gen3 game: {game}")
        self.game = game
        self.memory: GameMemoryMap = EMERALD_MEMORY if game == "emerald" else FIRERED_MEMORY

    def _pointer(self, mem: Mem, symbol: int) -> int:
        pointer = mem.u32(symbol)
        if pointer & 3 or not 0x02000000 <= pointer < 0x02040000:
            raise ValueError(f"save block pointer not initialised: {pointer:#x}")
        return pointer

    def _read(self, mem: Mem) -> RefereeSnapshot:
        m = self.memory
        sb1, sb2 = self._pointer(mem, m.save1_ptr), self._pointer(mem, m.save2_ptr)
        x, y, group, number = struct.unpack("<hhBB", mem.read(sb1, 6))
        flags = mem.read(sb1 + m.flags_offset, 0x120)
        base = _GEN3_BADGE_FLAG[self.game]
        badges = sum(bool(flags[(base + i) // 8] & (1 << ((base + i) & 7))) for i in range(8))
        key = mem.u32(sb2 + m.encryption_key_offset)
        money: int | None = mem.u32(sb1 + _GEN3_MONEY_OFFSET[self.game]) ^ key
        count = mem.u8(m.party_count)
        problems: list[str] = []
        if count > 6:
            return invalid_snapshot(self.game, f"party count {count} > 6")
        mons: list[_Mon] = []
        for slot in range(count):
            data = decode_gen3_party_slot(mem.read(m.party + slot * GEN3_PARTY_STRUCT, GEN3_PARTY_STRUCT))
            if not data["valid_checksum"]:
                problems.append(f"slot {slot}: bad checksum")
            mons.append(_Mon(int(data["species"]), int(data["level"]), int(data["hp"]), int(data["maxHP"])))
        _mons_ok(mons, self.max_species, problems)
        if money is not None and money > 999_999:
            problems.append(f"money {money}")
            money = None
        in_battle = bool(mem.u8(m.main + 0x439) & 2)
        trainer = in_battle and bool(mem.u32(m.battle_flags) & 8)
        controllable = self._controllable(mem, in_battle)
        frac, levels = _summary(mons)
        return RefereeSnapshot(
            game=self.game, map_id=(group, number), x=x, y=y, in_battle=in_battle, badges=badges,
            party_count=count, party_hp_frac=frac, party_levels=levels, money=money,
            player_controllable=controllable, valid=not problems, invalid_reason="; ".join(problems),
            extra={"trainer_battle": trainer, "party_species": [mon.species for mon in mons]})

    def _controllable(self, mem: Mem, in_battle: bool) -> bool:
        m = self.memory
        mode = mem.u8(m.script + 1)
        transition = mem.u8(m.avatar + 3)
        player = mem.u8(m.avatar + 5)
        if player >= 16 or in_battle:
            return False
        frozen = bool(mem.u32(m.objects + 36 * player) & (1 << 8))
        return (mode == 0 and transition != 1 and not frozen and mem.u8(m.avatar + 6) == 0
                and mem.u8(_GEN3_LOCK_ADDRESS[self.game]) == 0)


# --------------------------------------------------------------------------------------------- gen 4
# Wild/trainer battle indicator: u32 at this static ARM9 address is non-zero only inside a battle.
GEN4_BATTLE_POINTER: dict[str, int] = {"platino": 0x02101FE8}


class Gen4Referee(_BaseReferee):
    """Platino / HeartGold (ES).  The save data lives on the heap behind a static pointer
    (``Gen4Layout.base_pointer``); general block = ``[pointer] + general_offset``; the Location {map, warp, x, z,
    dir} is kept live in that block (verified by walking), the party is six 236-byte encrypted structs.
    Party HP is only refreshed in the save block when a battle ends, so ``party_hp_frac`` is stale while
    ``in_battle``."""

    max_species = 493

    def __init__(self, game: str) -> None:
        self.game = game
        self.layout: Gen4Layout = gen4_layout(game)

    def _general(self, mem: Mem) -> int:
        pointer = mem.u32(self.layout.base_pointer)
        if not NDS_RAM_START <= pointer < NDS_RAM_END - 0x2000:
            raise ValueError(f"save pointer not initialised: {pointer:#x}")
        return pointer + self.layout.general_offset

    def _read(self, mem: Mem) -> RefereeSnapshot:
        lay = self.layout
        g = self._general(mem)
        map_id, _warp, x, z, _dir = struct.unpack("<5i", mem.read(g + lay.location, 20))
        count = mem.u32(g + lay.party_count)
        if count > 6:
            return invalid_snapshot(self.game, f"party count {count} > 6")
        problems: list[str] = []
        mons: list[_Mon] = []
        for slot in range(count):
            plain = pkm4.decrypt(mem.read(g + lay.party + slot * GEN4_PARTY_SIZE, GEN4_PARTY_SIZE))
            if plain is None:
                problems.append(f"slot {slot}: bad checksum")
                continue
            mon = pkm4.parse(plain)
            mons.append(_Mon(mon.species, mon.level, mon.hp, mon.max_hp))
        _mons_ok(mons, self.max_species, problems)
        badge_byte = mem.u8(g + lay.badges)
        badges = popcount(badge_byte)
        if lay.kanto_badges is not None:
            badges += popcount(mem.u8(g + lay.kanto_badges))
        money = mem.u32(g + lay.money)
        if money > 999_999:
            problems.append(f"money {money}")
        battle_address = GEN4_BATTLE_POINTER.get(self.game)
        in_battle = bool(mem.u32(battle_address)) if battle_address is not None else False
        unverified = ("in_battle", "player_controllable") if battle_address is None else ("player_controllable",)
        frac, levels = _summary(mons)
        return RefereeSnapshot(
            game=self.game, map_id=(map_id,), x=x, y=z, in_battle=in_battle, badges=badges,
            party_count=len(mons), party_hp_frac=frac, party_levels=levels,
            money=money if money <= 999_999 else None, player_controllable=None,
            valid=not problems, invalid_reason="; ".join(problems), unverified=unverified,
            extra={"party_species": [mon.species for mon in mons], "party_hp_stale_in_battle": True})


# --------------------------------------------------------------------------------------------- gen 5
GEN5_PARTY_STRUCT = 220
HEAP_START, HEAP_END = 0x02200000, 0x02400000


def decode_pk5_party(raw: bytes) -> _Mon | None:
    """Decrypt one 220-byte gen5 party Pokemon.  Same cipher as gen4 (LCG seeded with the checksum for the 128
    box bytes, with the PID for the 84 battle bytes, 24 block orders by ``((PID >> 13) & 31) % 24``); the
    battle block is shorter (84 instead of 100 bytes).  Returns None on checksum mismatch."""
    if len(raw) != GEN5_PARTY_STRUCT:
        raise ValueError(f"gen5 party struct is {GEN5_PARTY_STRUCT} bytes, got {len(raw)}")
    pid = int.from_bytes(raw[0:4], "little")
    check = int.from_bytes(raw[6:8], "little")
    shuffled = pkm4._crypt(raw[8:136], check)
    if pkm4.checksum(shuffled) != check:
        return None
    box = pkm4.unshuffle(shuffled, pid)
    battle = pkm4._crypt(raw[136:220], pid)  # bytes 0x88..0xDB of the plain struct
    return _Mon(species=int.from_bytes(box[0:2], "little"), level=battle[0x8C - 0x88],
                hp=int.from_bytes(battle[0x8E - 0x88:0x90 - 0x88], "little"),
                max_hp=int.from_bytes(battle[0x90 - 0x88:0x92 - 0x88], "little"))


@dataclass(frozen=True)
class Gen5Layout:
    """Black / Black 2 (ES).  The whole save (PKHeX ``SAV5BW``/``SAV5B2W2`` block table) is one contiguous heap
    buffer ``S`` that the game edits live (verified: trainer block at S+0x19400, money block, party block).

    ``S`` is reached by pointer chasing from two static ARM9 words that hold the SaveData object:
    ``[save_obj_ptr] = obj``, ``[obj+0x10] = payload``, ``[payload+0x34] = S`` (identical shape in both ROMs;
    ``save_obj_alt`` must hold the same value).  Live position comes from the field object
    ``[loc_root] = loc`` (heap; ``[loc] == obj``): ``loc+0x114 = {map u32, x fx32, z fx32, y fx32}`` (tile =
    value >> 16) and ``[loc+0x15c] == S+0x19500``.  ``loc_root`` lives in an overlay that the battle code
    overwrites, so during battles the position falls back to the save's PlayerPosition block (map id at +4,
    updated on every map change; x/y at +0x10/+0x18 are the arrival tile, stale after walking)."""
    game: str
    save_obj_ptr: int
    save_obj_alt: int
    loc_root: int
    misc_block: int                 # Misc block: money u32 +0, badge byte +4 (0x21200 BW, 0x21100 B2W2)
    battle_pointer: int | None      # static u32, non-zero heap pointer only inside a battle (Black only)
    verified: tuple[str, ...]       # fields verified against live game behaviour on this ROM


SAVE_OBJ_PAYLOAD, PAYLOAD_SAVE = 0x10, 0x34
LOC_MAP, LOC_X, LOC_Z, LOC_Y, LOC_SAVE_POS = 0x114, 0x118, 0x11C, 0x120, 0x15C
SAVE_PARTY, SAVE_TRAINER, SAVE_POSITION = 0x18E00, 0x19400, 0x19500
GEN5_LAYOUTS: dict[str, Gen5Layout] = {
    "negro": Gen5Layout("negro", save_obj_ptr=0x02146128, save_obj_alt=0x020A7258, loc_root=0x021E4B80,
                        misc_block=0x21200, battle_pointer=0x02140480,
                        verified=("map_id", "x", "y", "money", "party", "in_battle")),
    "negro2": Gen5Layout("negro2", save_obj_ptr=0x02140F20, save_obj_alt=0x0209A2F8, loc_root=0x021DBC20,
                         misc_block=0x21100, battle_pointer=None, verified=("map_id", "x", "y", "money")),
}


class Gen5Referee(_BaseReferee):
    """Pokemon Negro / Negro 2 (ES, gen5).  Fields not in ``Gen5Layout.verified`` are reported in
    ``snapshot.unverified``: the layout comes from PKHeX's public block table but was not observed to change
    in-game on this ROM (badges: no badge state exists; Negro 2: no party/battle state exists)."""

    max_species = 649

    def __init__(self, game: str) -> None:
        self.game = game
        self.layout = GEN5_LAYOUTS[game]

    @staticmethod
    def _heap(pointer: int, what: str) -> int:
        if pointer & 3 or not HEAP_START <= pointer < HEAP_END - 0x100:
            raise ValueError(f"{what} pointer not valid (loading?): {pointer:#x}")
        return pointer

    def _save_base(self, mem: Mem) -> tuple[int, int]:
        """(SaveData object, save buffer S) through the two static words."""
        lay = self.layout
        obj = self._heap(mem.u32(lay.save_obj_ptr), "SaveData object")
        if mem.u32(lay.save_obj_alt) != obj:
            raise ValueError("static SaveData pointers disagree")
        payload = self._heap(mem.u32(obj + SAVE_OBJ_PAYLOAD), "SaveData payload")
        return obj, self._heap(mem.u32(payload + PAYLOAD_SAVE), "save buffer")

    def _position(self, mem: Mem, obj: int, save: int) -> tuple[int, int, int, str]:
        """(map, x, y, source): live field object when reachable, else the save's PlayerPosition block."""
        lay = self.layout
        loc = mem.u32(lay.loc_root)
        if HEAP_START <= loc < HEAP_END - 0x200 and not loc & 3 and mem.u32(loc) == obj                 and mem.u32(loc + LOC_SAVE_POS) == save + SAVE_POSITION:
            map_id, x_fx, _z_fx, y_fx = struct.unpack("<4I", mem.read(loc + LOC_MAP, 16))
            return map_id, x_fx >> 16, y_fx >> 16, "field_object"
        block = mem.read(save + SAVE_POSITION, 0x20)
        map_id = struct.unpack_from("<I", block, 4)[0] & 0xFFFF
        return map_id, struct.unpack_from("<I", block, 0x10)[0] >> 16, struct.unpack_from("<I", block, 0x18)[0] >> 16,             "save_block"

    def _read(self, mem: Mem) -> RefereeSnapshot:
        lay = self.layout
        obj, save = self._save_base(mem)
        problems: list[str] = []
        name = struct.unpack("<8H", mem.read(save + SAVE_TRAINER + 4, 16))  # UTF-16 name, 0xFFFF terminated
        if 0xFFFF not in name or name[0] in (0, 0xFFFF):
            problems.append("trainer name not found in save block")
        map_id, x, y, source = self._position(mem, obj, save)
        money = mem.u32(save + lay.misc_block)
        if money > 999_999:
            problems.append(f"money {money}")
        badge_byte = mem.u8(save + lay.misc_block + 4)
        capacity, count = struct.unpack("<II", mem.read(save + SAVE_PARTY, 8))
        mons: list[_Mon] = []
        if capacity != 6 or count > 6:
            problems.append(f"party header capacity={capacity} count={count}")
            count = 0
        for slot in range(count):
            mon = decode_pk5_party(mem.read(save + SAVE_PARTY + 8 + slot * GEN5_PARTY_STRUCT, GEN5_PARTY_STRUCT))
            if mon is None:
                problems.append(f"slot {slot}: bad checksum")
                continue
            mons.append(mon)
        _mons_ok(mons, self.max_species, problems)
        in_battle = False
        if lay.battle_pointer is not None:
            in_battle = HEAP_START <= mem.u32(lay.battle_pointer) < HEAP_END
        unverified: tuple[str, ...] = ("badges", "player_controllable")
        if "in_battle" not in lay.verified:
            unverified += ("in_battle",)
        if "party" not in lay.verified:
            unverified += ("party_count", "party_hp_frac", "party_levels")
        if source != "field_object":
            unverified += ("x", "y")
        frac, levels = _summary(mons)
        return RefereeSnapshot(
            game=self.game, map_id=(map_id,), x=x, y=y, in_battle=in_battle,
            badges=popcount(badge_byte), party_count=len(mons), party_hp_frac=frac, party_levels=levels,
            money=money if money <= 999_999 else None, player_controllable=None, valid=not problems,
            invalid_reason="; ".join(problems), unverified=unverified,
            extra={"party_species": [m.species for m in mons], "save_base": save, "badge_byte": badge_byte,
                   "position_source": source})


# --------------------------------------------------------------------------------------------- registry
def referee_for(game: str) -> Referee:
    """The referee implementation for a game key of ``ares_u.gal.games.GAMES``."""
    if game == "rojo":
        return Gen1Referee()
    if game == "cristal":
        return Gen2Referee()
    if game in ("firered", "emerald"):
        return Gen3Referee(game)
    if game in ("platino", "heartgold"):
        return Gen4Referee(game)
    if game in GEN5_LAYOUTS:
        return Gen5Referee(game)
    raise ValueError(f"no referee for {game!r}; expected one of {GAME_KEYS}")


# --------------------------------------------------------------------------------------------- CLI / helpers
def open_bridge(game: str) -> Any:
    """A raw bridge for ``game`` (gen3 through the native FireRed/Emerald shim, the rest through ``ares_u.gal``)."""
    if game in ("firered", "emerald"):
        from ares_u.nav.env import DEFAULT_DLL, DEFAULT_ROMS
        from core.bridge.ffi_mgba import NativeLibMGBABridge

        return NativeLibMGBABridge(DEFAULT_DLL, DEFAULT_ROMS[game], is_emerald=game == "emerald")
    from ares_u.gal.backends import make_bridge
    from ares_u.gal.games import GAMES

    return make_bridge(GAMES[game])


def evaluate_states(game: str, states: list[str], settle_frames: int = 3) -> list[dict[str, Any]]:
    """Load each savestate, run ``settle_frames`` frames and return ``snapshot`` + ``self_check`` as JSON dicts.

    One call per process for NDS games (the DeSmuME library is a singleton)."""
    from pathlib import Path

    referee = referee_for(game)
    bridge = open_bridge(game)
    out: list[dict[str, Any]] = []
    try:
        for path in states:
            bridge.load_state(Path(path).read_bytes())
            for _ in range(settle_frames):
                bridge.step_frame()
            snap = referee.snapshot(bridge)
            out.append({"state": path, "snapshot": snap.to_json(), "problems": referee.self_check(bridge)})
    finally:
        bridge.close()
    return out


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Print the referee snapshot of savestates (JSON lines).")
    parser.add_argument("--game", required=True, choices=GAME_KEYS)
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("states", nargs="+")
    args = parser.parse_args()
    for item in evaluate_states(args.game, args.states, args.frames):
        print("@@" + json.dumps(item), flush=True)


if __name__ == "__main__":
    main()
