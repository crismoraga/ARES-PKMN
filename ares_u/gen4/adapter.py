"""Gen 4 (Platino / HeartGold, Spanish) RAM adapter: player, party, badges, battle -> ``ares_u.brain`` view.

Everything is read from RAM through the static save pointer of :mod:`ares_u.gen4.layout` (no screen
parsing), so the numbers are exact:

* ``player()``  Location {map_id, x, z} of the save block (live on every step and warp);
* ``party()``   the six encrypted 236-byte party structs, decrypted with :mod:`ares_u.gen4.pkm`;
* ``badges()``  popcount of the badge byte (HeartGold adds the Kanto byte);
* ``battle()``  the in-battle ``BattleMon`` structs (plain, 0xC0 bytes each, see :data:`BATTLE_MON`) found
  next to each other in the battle heap; located by scanning for the active party member's
  species + stats and validated against the party (see ``find_battlers``);
* ``to_battle_view()`` builds the game-agnostic :class:`ares_u.brain.api.BattleView`.

Species/moves/types come from ``gen4_dex.json`` (extracted from the Platino ROM by
:mod:`ares_u.gen4.romdata`), so move categories are the real Gen 4 physical/special split.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ares_u.brain.api import BattleView, MonView, MoveView
from ares_u.gen4.layout import RAM_END, RAM_START, Gen4Layout, layout
from ares_u.gen4.pkm import PARTY_SIZE, Pokemon, decrypt, parse, status_name

DEX_PATH = Path(__file__).with_name("gen4_dex.json")
STAT_KEYS = ("atk", "def", "spe", "spa", "spd")


@dataclass(frozen=True)
class BattleMonLayout:
    """Offsets inside the battle-side ``BattleMon`` struct (pokeplatinum ``BattleMon``), verified on RAM."""
    size: int = 0xC0
    species: int = 0x00
    stats: int = 0x02      # atk, def, spe, spa, spd (u16 each)
    moves: int = 0x0C      # 4 x u16
    stages: int = 0x18     # 8 x s8 (hp, atk, def, spe, spa, spd, acc, eva), 6 = neutral
    type1: int = 0x24
    type2: int = 0x25
    ability: int = 0x27
    pp: int = 0x2C         # 4 x u8
    level: int = 0x34
    hp: int = 0x4C         # s32
    max_hp: int = 0x50     # u32
    status: int = 0x6C     # u32, same encoding as the party struct


BATTLE_MON = BattleMonLayout()
GEN4_TYPE_IDS = ("normal", "fighting", "flying", "poison", "ground", "rock", "bug", "ghost", "steel", "???",
                 "fire", "water", "grass", "electric", "psychic", "ice", "dragon", "dark")


@lru_cache(maxsize=1)
def dex() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(DEX_PATH.read_text(encoding="utf-8"))
    return data


def species_info(species: int) -> tuple[str, tuple[str, ...]]:
    entry = dex()["species"][species] if 0 <= species < len(dex()["species"]) else ["?", "???", "???", []]
    types = (entry[1],) if entry[1] == entry[2] else (entry[1], entry[2])
    return str(entry[0]), tuple(str(t) for t in types)


def move_view(move_id: int, pp: int) -> MoveView:
    moves = dex()["moves"]
    entry = moves[move_id] if 0 <= move_id < len(moves) else moves[0]
    return MoveView(name=str(entry[0]), type=str(entry[2]), power=int(entry[3]), accuracy=int(entry[4]), pp=pp,
                    category=str(entry[6]), gen3_move_id=move_id if move_id <= 354 else None,
                    max_pp=int(entry[5]), priority=int(entry[7]))


def mon_view_from_party(mon: Pokemon) -> MonView:
    name, types = species_info(mon.species)
    moves = [move_view(m, pp) for m, pp in zip(mon.moves, mon.pp) if m]
    return MonView(species=name, national_dex=mon.species, level=mon.level, hp=mon.hp, max_hp=mon.max_hp,
                   types=types, status=mon.status_name, moves=moves, stats=dict(mon.stats))


@dataclass
class Battler:
    """One ``BattleMon`` read from RAM (all plain values)."""
    address: int
    species: int
    level: int
    hp: int
    max_hp: int
    stats: dict[str, int]
    moves: tuple[int, int, int, int]
    pp: tuple[int, int, int, int]
    stages: dict[str, int]
    types: tuple[str, ...]
    status: str

    def plausible(self) -> bool:
        return (1 <= self.species <= 493 and 1 <= self.level <= 100 and 0 <= self.hp <= self.max_hp
                and 0 < self.max_hp < 1000 and all(m <= 467 for m in self.moves) and self.moves[0] != 0)


def parse_battler(raw: bytes, address: int = 0) -> Battler:
    o = BATTLE_MON

    def u16(off: int) -> int:
        return int.from_bytes(raw[off:off + 2], "little")

    stats = {key: u16(o.stats + 2 * i) for i, key in enumerate(STAT_KEYS)}
    stage_raw = raw[o.stages:o.stages + 8]
    stages = {key: int(stage_raw[i]) - 6 for i, key in
              ((1, "atk"), (2, "def"), (3, "spe"), (4, "spa"), (5, "spd"), (6, "acc"), (7, "eva"))}
    t1, t2 = raw[o.type1], raw[o.type2]
    names = tuple(GEN4_TYPE_IDS[t] if t < len(GEN4_TYPE_IDS) else "???" for t in ((t1,) if t1 == t2 else (t1, t2)))
    return Battler(address=address, species=u16(o.species), level=raw[o.level],
                   hp=int.from_bytes(raw[o.hp:o.hp + 4], "little", signed=True),
                   max_hp=int.from_bytes(raw[o.max_hp:o.max_hp + 4], "little"), stats=stats,
                   moves=(u16(o.moves), u16(o.moves + 2), u16(o.moves + 4), u16(o.moves + 6)),
                   pp=(raw[o.pp], raw[o.pp + 1], raw[o.pp + 2], raw[o.pp + 3]), stages=stages, types=names,
                   status=status_name(int.from_bytes(raw[o.status:o.status + 4], "little")))


def battle_signature(mon: Pokemon) -> bytes:
    """species + five stats as they appear at the head of the ``BattleMon`` struct."""
    return np.array([mon.species] + [mon.stats.get(k, 0) for k in STAT_KEYS], "<u2").tobytes()


def find_battlers(ram: bytes, party: list[Pokemon], base: int = RAM_START) -> tuple[Battler, Battler] | None:
    """Locate (player battler, enemy battler) in a RAM image.

    The player's active ``BattleMon`` starts with the species and stats of a party member; in a single
    battle the enemy struct is the next one (``+0xC0``). Returns None outside battles.
    """
    for mon in party:
        if mon.hp <= 0 or not mon.stats:
            continue
        pos = ram.find(battle_signature(mon))
        while pos >= 0:
            me = parse_battler(ram[pos:pos + BATTLE_MON.size], base + pos)
            nxt = pos + BATTLE_MON.size
            enemy = parse_battler(ram[nxt:nxt + BATTLE_MON.size], base + nxt)
            if me.plausible() and me.level == mon.level and enemy.plausible():
                return me, enemy
            pos = ram.find(battle_signature(mon), pos + 2)
    return None


def battler_view(b: Battler, own: bool, revealed: tuple[int, ...] = ()) -> MonView:
    name, types = species_info(b.species)
    move_ids = b.moves if own else tuple(m for m in b.moves if m in revealed)
    moves = [move_view(m, b.pp[i] if own else 0) for i, m in enumerate(move_ids) if m]
    return MonView(species=name, national_dex=b.species, level=b.level, hp=b.hp, max_hp=b.max_hp,
                   types=b.types or types, status=b.status, moves=moves, stats=dict(b.stats) if own else None,
                   stages=dict(b.stages))


@dataclass
class Player:
    map_id: int
    warp: int
    x: int
    z: int
    facing: int


@dataclass
class BattleState:
    me: Battler
    enemy: Battler
    is_wild: bool = True
    revealed: set[int] = field(default_factory=set)


class Gen4Adapter:
    """Reads a running NDS game (DeSmuME or melonDS bridge of ``ares_u.gal``)."""

    def __init__(self, bridge: Any, game: str) -> None:
        self.bridge, self.game = bridge, game
        self.layout: Gen4Layout = layout(game)
        self._battler_addr: int | None = None

    # ------------------------------------------------------------------ raw memory
    def read(self, address: int, size: int) -> bytes:
        emu = getattr(self.bridge, "_emu", None)
        if emu is not None and not hasattr(self.bridge, "ram"):
            return bytes(emu.memory.unsigned[address:address + size])
        return bytes(self.bridge.read(address, size))

    def u32(self, address: int) -> int:
        return int.from_bytes(self.read(address, 4), "little")

    def ram(self) -> bytes:
        if hasattr(self.bridge, "ram"):
            return bytes(self.bridge.ram())
        return self.read(RAM_START, RAM_END - RAM_START)

    def general(self) -> int:
        return self.u32(self.layout.base_pointer) + self.layout.general_offset

    # ------------------------------------------------------------------ overworld
    def player(self) -> Player:
        raw = self.read(self.general() + self.layout.location, 20)
        m, w, x, z, d = (int(v) for v in np.frombuffer(raw, dtype="<i4"))
        return Player(map_id=m, warp=w, x=x, z=z, facing=d)

    def money(self) -> int:
        return self.u32(self.general() + self.layout.money)

    def badges(self) -> int:
        g = self.general()
        count = bin(self.read(g + self.layout.badges, 1)[0]).count("1")
        if self.layout.kanto_badges is not None:
            count += bin(self.read(g + self.layout.kanto_badges, 1)[0]).count("1")
        return count

    def party(self) -> list[Pokemon]:
        g = self.general()
        count = min(self.u32(g + self.layout.party_count), 6)
        raw = self.read(g + self.layout.party, PARTY_SIZE * count)
        out = []
        for slot in range(count):
            plain = decrypt(raw[slot * PARTY_SIZE:(slot + 1) * PARTY_SIZE])
            if plain is not None:
                out.append(parse(plain))
        return out

    # ------------------------------------------------------------------ battle
    def battle(self, party: list[Pokemon] | None = None) -> BattleState | None:
        """Current single battle, or None. Re-uses the last struct address while it stays valid."""
        party = self.party() if party is None else party
        if self._battler_addr is not None:
            raw = self.read(self._battler_addr, 2 * BATTLE_MON.size)
            me = parse_battler(raw[:BATTLE_MON.size], self._battler_addr)
            enemy = parse_battler(raw[BATTLE_MON.size:], self._battler_addr + BATTLE_MON.size)
            if me.plausible() and enemy.plausible() and any(m.species == me.species for m in party):
                return BattleState(me=me, enemy=enemy)
        found = find_battlers(self.ram(), party)
        if found is None:
            self._battler_addr = None
            return None
        self._battler_addr = found[0].address
        return BattleState(me=found[0], enemy=found[1])

    def to_battle_view(self, state: BattleState, party: list[Pokemon] | None = None, turn: int = 0) -> BattleView:
        party = self.party() if party is None else party
        views = [mon_view_from_party(m) for m in party]
        active = next((i for i, m in enumerate(party) if m.species == state.me.species), 0)
        return BattleView(game=self.game, generation=4, me=battler_view(state.me, own=True),
                          enemy=battler_view(state.enemy, own=False, revealed=tuple(state.revealed)),
                          party=views, active_index=active, is_wild=state.is_wild, can_switch=len(party) > 1,
                          can_run=state.is_wild, turn=turn, enemy_remaining=1 if state.is_wild else None)
