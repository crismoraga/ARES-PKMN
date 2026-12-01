"""Gen 2 adapter (Pokemon Cristal, Spanish).

RAM layout: pret/pokecrystal WRAM symbols. Unlike Gen 1 (Rojo ES is shifted by 5 bytes), the
Spanish Crystal keeps the US addresses for everything checked so far. ``$D000-$DFFF`` is the
switchable WRAM bank: it is read as bank 1 (the overworld bank). Verified on the Spanish ROM by
observation (eng4, 2026-11-28; probes in the universal stream notes):

==============================  =======  ===================================================
symbol                          address  how it was verified
==============================  =======  ===================================================
wTilemap (20x18)                $C4A0    START menu "MOCHILA ... GUARDAR" decoded
wOverworldMapBlocks             $C800    stride width+6, 3-block border; rows match ROM blocks
wMapTileset/wEnvironment        $D199    3 (INDOOR) in the house; attributes ptr $D19B
wMapAttributes (border,h,w..)   $D19D    3x4 blocks in PLAYERS_HOUSE_2F, 4x5 in 1F
wMapConnections + 4 structs     $D1A8    mask 0 indoors, 12-byte structs, $FF group = none
wTileset (gfx, blocks, coll.)   $D1D9    collision ptr -> 4 bytes/block (07 wall, 7A stairs...)
wPlayerStruct (object_struct)   $D4D6    +8 facing (0/4/8/C), +7 walking ($FF idle), +16 x+4
wMapObjects (16 bytes each)     $D71E    PLAYERS_HOUSE_2F console object = ROM object_event
wMapGroup/Number/Y/X            $DCB5    walking/stairs change them (24,7) -> (24,6)
==============================  =======  ===================================================

Battle / party / bag addresses are the pokecrystal ones (``SYM``) and are re-checked at run time by
``Gen2Adapter.sanity`` (party species must be valid dex numbers).

Map events (warps, signs, objects) live in ROM in Gen 2: they are read through the map's events
pointer ($D1A6, bank = scripts bank $D1A3).
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ares_u.gal.games import GameSpec

from .adapter import TILE_SPACE, GameAdapter, GBScreenParser, base_charmap
from .gen1 import EFFECT_PHRASES_ES, SPANISH_GEN1, TYPE_WORDS_ES
from .model import (COUNTER, FLOOR, GRASS, LEDGE_DOWN, LEDGE_LEFT, LEDGE_RIGHT, WALL, WARP_CELL, BattleInfo,
                    Connection, Direction, MapInfo, MapKey, Mode, MonInfo, MoveInfo, Npc, ScreenInfo, Snapshot, Warp)
from .typechart import GB_TYPE_IDS

SYM: dict[str, int] = {
    "wTilemap": 0xC4A0, "wBattleMon": 0xC62C, "wOverworldMapBlocks": 0xC800,
    "wMapAttributesBank": 0xD198, "wMapTileset": 0xD199, "wEnvironment": 0xD19A,
    "wMapBorderBlock": 0xD19D, "wMapHeight": 0xD19E, "wMapWidth": 0xD19F,
    "wMapBlocksBank": 0xD1A0, "wMapScriptsBank": 0xD1A3, "wMapEventsPointer": 0xD1A6,
    "wMapConnections": 0xD1A8, "wNorthMapConnection": 0xD1A9, "wTileset": 0xD1D9,
    "wEnemyMon": 0xD206, "wBattleMode": 0xD22D,
    "wPlayerStatLevels": 0xC6CC, "wEnemyStatLevels": 0xC6D4,
    "wPlayerStruct": 0xD4D6, "wMapObjects": 0xD71E,
    "wMoney": 0xD84E, "wJohtoBadges": 0xD857, "wKantoBadges": 0xD858,
    "wNumItems": 0xD892, "wItems": 0xD893, "wNumKeyItems": 0xD8BC, "wKeyItems": 0xD8BD,
    "wNumBalls": 0xD8D7, "wBalls": 0xD8D8, "wEventFlags": 0xDA72,
    "wMapGroup": 0xDCB5, "wPartyCount": 0xDCD7, "wPartyMons": 0xDCDF, "wPokedexCaught": 0xDE99,
}

STAGE_STATS = ("atk", "def", "spe", "spa", "spd", "acc", "eva")  # pokecrystal STAT_LEVEL order; 7 = neutral
PARTY_MON_SIZE = 48
BATTLE_MON_SIZE = 32
OBJECT_STRUCT_SIZE = 0x28
NUM_OBJECT_STRUCTS = 13
NUM_EVENT_BYTES = 250
FACING = {0x0: "down", 0x4: "up", 0x8: "left", 0xC: "right"}

# Collision types (pokecrystal constants/collision_constants.asm).
COLL_GRASS = frozenset({0x10, 0x14, 0x18, 0x1C})
COLL_COUNTERS = frozenset({0x90})
LEDGES = {0xA0: LEDGE_RIGHT, 0xA1: LEDGE_LEFT, 0xA3: LEDGE_DOWN, 0xA4: LEDGE_DOWN, 0xA5: LEDGE_DOWN}
OUTDOOR_ENVIRONMENTS = frozenset({1, 2})  # TOWN, ROUTE (wEnvironment)

ITEM_POCKET_KEY = 2

MAP_NAMES_GEN2: dict[tuple[int, int], str] = {
    (24, 1): "Ruta 26", (24, 2): "Ruta 27", (24, 3): "Ruta 29", (24, 4): "Pueblo Primavera",
    (24, 5): "Laboratorio de Elm", (24, 6): "Casa (1F)", (24, 7): "Casa (2F)", (24, 8): "Casa vecina",
    (24, 9): "Casa de Elm", (24, 11): "Puerta Ruta 29/46",
    (26, 1): "Ruta 30", (26, 2): "Ruta 31", (26, 3): "Ciudad Cerezo", (26, 4): "Tienda de Cerezo",
    (26, 5): "Centro Pokemon Cerezo", (26, 6): "Casa de Cerezo", (26, 7): "Casa del guia",
    (26, 8): "Casa de Cerezo 2", (26, 9): "Casa de las bayas", (26, 10): "Casa del Sr. Pokemon",
    (26, 11): "Puerta Ruta 31/Malva",
    (10, 1): "Ruta 32", (10, 2): "Ruta 35", (10, 3): "Ruta 36", (10, 4): "Ruta 37", (10, 5): "Ciudad Malva",
    (10, 6): "Tienda de Malva", (10, 7): "Gimnasio Malva", (10, 8): "Escuela Pokemon", (10, 9): "Casa de Malva",
    (10, 10): "Centro Pokemon Malva", (10, 11): "Casa de Kyle", (10, 12): "Puerta Ruinas Alfa",
    (10, 13): "Centro Pokemon Ruta 32",
    (3, 1): "Torre Bellsprout 1F", (3, 2): "Torre Bellsprout 2F", (3, 3): "Torre Bellsprout 3F",
    (20, 1): "Centro Pokemon 2F",
}
# The first rival battle happens in Cherrygrove City (26.3) on the way back from Mr. Pokemon: measurement only.
RIVAL_FLAGS = {"trainer_won@26.3"}
SPRITE_POKE_BALL = 0x54  # verified: the three starter balls in Elm's lab (diag-c2 latest.state)
STORY_MAPS = {"left_new_bark": (24, 3), "cherrygrove": (26, 3), "mr_pokemon_house": (26, 10),
              "violet": (10, 5), "sprout_tower": (3, 1)}


def _encode(text: str) -> bytes:
    return bytes(0x7F if c == " " else 0x80 + ord(c) - ord("A") for c in text)


def _status(byte: int) -> str:
    if byte & 0x07:
        return "slp"
    if byte & 0x08:
        return "psn"
    if byte & 0x10:
        return "brn"
    if byte & 0x20:
        return "frz"
    if byte & 0x40:
        return "par"
    return ""


def classify_collision(value: int) -> int:
    """Gen 2 collision byte -> model cell class (walls, water and trees are not walkable)."""
    if value in COLL_GRASS:
        return GRASS
    if value in LEDGES:
        return LEDGES[value]
    if value in COLL_COUNTERS:
        return COUNTER
    if value == 0x00 or 0x70 <= value <= 0x7F or 0xB0 <= value <= 0xBF or value in (0x01, 0x03, 0x04, 0x40):
        return FLOOR
    return WALL


class Gen2Adapter(GameAdapter):
    generation = 2

    def __init__(self, spec: GameSpec, bridge: Any | None = None) -> None:
        super().__init__(spec, bridge)
        self.key = spec.key
        charmap = base_charmap()
        charmap.update(SPANISH_GEN1)
        self.parser = GBScreenParser(charmap)
        self._load_rom_tables()
        self._map_cache: MapInfo | None = None
        self._map_cache_key: tuple[Any, ...] = ()

    # ------------------------------------------------------------------ ROM data
    def _load_rom_tables(self) -> None:
        rom = self.rom
        # Moves: 7 bytes (anim, effect, power, type, accuracy, pp, effect chance), POUND first.
        moves_at = rom.find(bytes([0x01, 0x00, 0x28, 0x00, 0xFF, 0x23, 0x00, 0x02]))
        self.move_data: dict[int, tuple[int, int, str, int, int]] = {}
        if moves_at >= 0:
            for index in range(251):
                _, effect, power, type_id, accuracy, pp, _ = rom[moves_at + 7 * index: moves_at + 7 * index + 7]
                self.move_data[index + 1] = (effect, power, GB_TYPE_IDS.get(type_id, "normal"),
                                             round(accuracy * 100 / 255), pp)
        self.move_names = self._name_list(_encode("DESTRUCTOR") + b"\x50", 251)
        self._move_lookup = sorted(((n, i) for i, n in self.move_names.items() if len(n) >= 3), key=lambda t: -len(t[0]))
        self.item_names = self._name_list(_encode("MASTER BALL") + b"\x50" + _encode("ULTRA BALL") + b"\x50", 255)
        # Item attributes: 7 bytes (price LE, held effect, param, property, pocket, help).
        attrs_at, start = -1, rom.find(b"\xb0\x04")
        while start >= 7:
            base = start - 7
            if rom[base:base + 2] == b"\x00\x00" and rom[base + 21:base + 23] == b"\x58\x02" \
                    and rom[base + 28:base + 30] == b"\xc8\x00":
                attrs_at = base
                break
            start = rom.find(b"\xb0\x04", start + 1)
        self.item_pockets: dict[int, int] = {}
        if attrs_at >= 0:
            for index in range(1, 256):
                self.item_pockets[index] = rom[attrs_at + 7 * (index - 1) + 5]
        # Species names: fixed 10 bytes, BULBASAUR first. Base stats: 32 bytes, types at +7/+8.
        names_at = rom.find(_encode("BULBASAUR") + b"\x50")
        self.species_names: dict[int, str] = {}
        if names_at >= 0:
            for index in range(251):
                raw = rom[names_at + 10 * index: names_at + 10 * index + 10].split(b"\x50")[0]
                self.species_names[index + 1] = self.parser.decode(raw)
        base_at = rom.find(bytes([1, 45, 49, 49, 45, 65, 65, 0x16, 0x03]))
        self.species_types: dict[int, tuple[str, ...]] = {}
        if base_at >= 0:
            for index in range(251):
                t1, t2 = rom[base_at + 32 * index + 7], rom[base_at + 32 * index + 8]
                self.species_types[index + 1] = tuple(dict.fromkeys(GB_TYPE_IDS.get(t, "normal") for t in (t1, t2)))

    def _name_list(self, signature: bytes, count: int) -> dict[int, str]:
        at = self.rom.find(signature)
        out: dict[int, str] = {}
        if at < 0:
            return out
        cursor = at
        for index in range(count):
            end = self.rom.index(0x50, cursor)
            out[index + 1] = self.parser.decode(self.rom[cursor:end])
            cursor = end + 1
        return out

    # ------------------------------------------------------------------ RAM helpers
    def ram(self, symbol: str, size: int = 1, offset: int = 0) -> bytes:
        address = SYM[symbol] + offset
        return self.read(address, size, 1 if address >= 0xD000 else -1)

    def ram8(self, symbol: str, offset: int = 0) -> int:
        return self.ram(symbol, 1, offset)[0]

    def rom_bytes(self, bank: int, pointer: int, size: int) -> bytes:
        offset = pointer if pointer < 0x4000 else bank * 0x4000 + (pointer - 0x4000)
        return self.rom[offset:offset + size]

    def tilemap(self) -> NDArray[np.uint8]:
        return np.frombuffer(self.ram("wTilemap", 360), dtype=np.uint8).reshape(18, 20)

    # ------------------------------------------------------------------ basic state
    def position(self) -> tuple[MapKey, int, int]:
        group, number, y, x = self.ram("wMapGroup", 4)
        return (group, number), x, y

    def facing(self) -> Direction:
        value = FACING.get(self.ram8("wPlayerStruct", 8) & 0xC, "down")
        return value  # type: ignore[return-value]

    def is_walking(self) -> bool:
        return self.ram8("wPlayerStruct", 7) != 0xFF

    def in_battle(self) -> bool:
        return self.ram8("wBattleMode") in (1, 2)

    def dialog_open(self) -> bool:
        tiles = self.tilemap()
        return (int(tiles[12, 0]), int(tiles[17, 19])) == (0x79, 0x7E)

    def menu_index(self) -> int:
        menu = self.screen().menu
        return menu.selected if menu is not None else 0

    def map_name(self, key: MapKey) -> str:
        return MAP_NAMES_GEN2.get((key[0], key[1]), f"Mapa {key[0]}.{key[1]}")

    def invalidate(self) -> None:
        self._map_cache = None
        self._map_cache_key = ()

    # ------------------------------------------------------------------ party / battle
    def _move(self, move_id: int, pp_byte: int) -> MoveInfo:
        effect, power, type_name, accuracy, max_pp = self.move_data.get(move_id, (0, 0, "normal", 100, 0))
        return MoveInfo(move_id=move_id, name=self.move_names.get(move_id, f"MOVE{move_id}"), type=type_name,
                        power=power, accuracy=accuracy, pp=pp_byte & 0x3F, max_pp=max_pp, effect=effect)

    def _mon(self, data: bytes, battle: bool) -> MonInfo:
        species = data[0]

        def word(at: int) -> int:
            return int.from_bytes(data[at:at + 2], "big")

        if battle:
            level, status, hp, max_hp, base, pps = data[13], data[14], word(16), word(18), 20, data[8:12]
            types = tuple(dict.fromkeys(GB_TYPE_IDS.get(t, "normal") for t in (data[30], data[31])))
        else:
            level, status, hp, max_hp, base, pps = data[31], data[32], word(34), word(36), 38, data[23:27]
            types = self.species_types.get(species, ("normal",))
        stats = {"atk": word(base), "def": word(base + 2), "spe": word(base + 4), "spa": word(base + 6),
                 "spd": word(base + 8)}
        moves = tuple(self._move(move_id, pps[slot]) for slot, move_id in enumerate(data[2:6]) if move_id)
        return MonInfo(species_id=species, national_dex=species, name=self.species_names.get(species, f"#{species}"),
                       level=level, hp=hp, max_hp=max_hp, types=types, status=_status(status), moves=moves,
                       stats=stats)

    def _stages(self, symbol: str) -> dict[str, int]:
        """Stat stages (-6..+6) of the battler; empty when the bytes do not look like stat levels."""
        raw = self.ram(symbol, len(STAGE_STATS))
        if not all(1 <= value <= 13 for value in raw):
            return {}
        return {stat: value - 7 for stat, value in zip(STAGE_STATS, raw)}

    def party(self) -> tuple[MonInfo, ...]:
        count = self.ram8("wPartyCount")
        if not 0 <= count <= 6:
            return ()
        raw = self.ram("wPartyMons", PARTY_MON_SIZE * count)
        mons = []
        for i in range(count):
            chunk = raw[i * PARTY_MON_SIZE:(i + 1) * PARTY_MON_SIZE]
            if not 0 < chunk[0] <= 251 or chunk[31] == 0:
                break
            mons.append(self._mon(chunk, battle=False))
        return tuple(mons)

    def battle(self) -> BattleInfo | None:
        kind = self.ram8("wBattleMode")
        if kind not in (1, 2):
            return None
        me_raw = self.read(SYM["wBattleMon"], BATTLE_MON_SIZE)
        enemy_raw = self.ram("wEnemyMon", BATTLE_MON_SIZE)
        me = self._mon(me_raw, battle=True) if 0 < me_raw[0] <= 251 else None
        enemy = self._mon(enemy_raw, battle=True) if 0 < enemy_raw[0] <= 251 else None
        if me is not None:
            me = replace(me, stages=self._stages("wPlayerStatLevels"))
        if enemy is not None:
            enemy = replace(enemy, stages=self._stages("wEnemyStatLevels"))
        active = 0
        if me is not None:
            for index, mon in enumerate(self.party()):
                if mon.species_id == me.species_id and mon.level == me.level:
                    active = index
                    break
        return BattleInfo(kind="wild" if kind == 1 else "trainer", me=me, enemy=enemy, active_index=active)

    def bag(self) -> tuple[tuple[int, int], ...]:
        out: list[tuple[int, int]] = []
        count = self.ram8("wNumItems")
        if 0 <= count <= 20:
            raw = self.ram("wItems", 2 * count)
            out += [(raw[2 * i], raw[2 * i + 1]) for i in range(count)]
        count = self.ram8("wNumKeyItems")
        if 0 <= count <= 25:
            out += [(item, 1) for item in self.ram("wKeyItems", count)]
        count = self.ram8("wNumBalls")
        if 0 <= count <= 12:
            raw = self.ram("wBalls", 2 * count)
            out += [(raw[2 * i], raw[2 * i + 1]) for i in range(count)]
        return tuple(out)

    def event_flag_count(self) -> int:
        raw = np.frombuffer(self.ram("wEventFlags", NUM_EVENT_BYTES), dtype=np.uint8)
        return int(np.unpackbits(raw).sum())

    def badges(self) -> int:
        return bin(self.ram8("wJohtoBadges")).count("1") + bin(self.ram8("wKantoBadges")).count("1")

    def money(self) -> int:
        return int.from_bytes(self.ram("wMoney", 3), "big")

    def dex_owned(self) -> int:
        raw = np.frombuffer(self.ram("wPokedexCaught", 32), dtype=np.uint8)
        return int(np.unpackbits(raw).sum())

    def joy_locked(self) -> bool:
        return False

    # ------------------------------------------------------------------ localisation / milestones
    def item_name(self, item_id: int) -> str:
        return self.item_names.get(item_id, f"objeto {item_id}")

    def is_key_item(self, item_id: int) -> bool:
        pocket = self.item_pockets.get(item_id)
        return True if pocket is None else pocket == ITEM_POCKET_KEY

    def type_words(self) -> dict[str, str]:
        return dict(TYPE_WORDS_ES)

    def effectiveness_phrases(self) -> list[tuple[str, float]]:
        return list(EFFECT_PHRASES_ES)

    def find_move_in_text(self, text: str) -> MoveInfo | None:
        upper = f" {text} "
        for name, move_id in self._move_lookup:
            index = upper.find(name)
            if index > 0 and not upper[index - 1].isalpha() and not upper[index + len(name)].isalpha():
                return self._move(move_id, self.move_data.get(move_id, (0, 0, "normal", 100, 0))[4])
        return None

    def milestones(self, snap: Snapshot, visited: set[MapKey], flags: set[str]) -> list[str]:
        out = []
        if snap.party:
            out.append("starter")
        if "first_battle_won" in flags:
            out.append("first_battle_won")
        if any(flag.startswith("trainer_won@") and flag in RIVAL_FLAGS for flag in flags):
            out.append("rival_beaten")
        for name, key in STORY_MAPS.items():
            if key in visited:
                out.append(name)
        if self.ram8("wJohtoBadges") & 1:
            out.append("zephyr_badge")
        return out

    # ------------------------------------------------------------------ screen
    def screen(self) -> ScreenInfo:
        tiles = self.tilemap().copy()
        # Gen 2 draws the blinking "more text" arrow on the bottom border (row 17, col 18): read it
        # as the prompt and hide the blink so the screen signature stays static while waiting.
        arrow = bool(tiles[17, 18] == 0xEE or tiles[16, 18] == 0xEE)
        if tiles[17, 18] == 0xEE:
            tiles[17, 18] = 0x7A
        info = self.parser.screen(tiles)
        if arrow and not info.prompt:
            info = ScreenInfo(lines=info.lines, textbox=info.textbox, prompt=True, menu=info.menu,
                              naming=info.naming, rows=info.rows)
        if info.menu is not None:
            labels = info.menu.options
            kind = "generic"
            if len(labels) == 2 and all(len(label) <= 3 for label in labels):
                kind = "yesno"
            elif self.in_battle() and len(labels) == 4 and info.menu.cursor_row >= 12:
                kind = "battle_main" if any(label in ("LUCHA", "FIGHT") for label in labels) else "battle"
            info = ScreenInfo(lines=info.lines, textbox=info.textbox, prompt=info.prompt,
                              menu=type(info.menu)(cursor_row=info.menu.cursor_row, cursor_col=info.menu.cursor_col,
                                                   options=info.menu.options, selected=info.menu.selected,
                                                   kind=kind, positions=info.menu.positions),
                              naming=self._naming(tiles), rows=info.rows)
        elif self._naming(tiles):
            info = ScreenInfo(lines=info.lines, textbox=info.textbox, prompt=info.prompt, menu=None, naming=True,
                              rows=info.rows)
        return info

    @staticmethod
    def _naming(tiles: NDArray[np.uint8]) -> bool:
        letters = 0
        for row in range(2, 16):
            line = tiles[row, 1:19]
            letters += int(np.sum((line >= 0x80) & (line <= 0x99) & (np.roll(line, 1) == TILE_SPACE)
                                  & (np.roll(line, -1) == TILE_SPACE)))
        return letters >= 20

    # ------------------------------------------------------------------ map
    def map_signature(self) -> bytes:
        return self.ram("wMapAttributesBank", 0x40) + self.read(SYM["wOverworldMapBlocks"], 0x200)

    def map_info(self) -> MapInfo:
        self.ensure_settled()
        header = self.ram("wMapGroup", 2) + self.ram("wMapAttributesBank", 0x11)
        blocks = self.read(SYM["wOverworldMapBlocks"], 0x200)
        cache_key = (header, hash(blocks))
        if self._map_cache is not None and self._map_cache_key == cache_key:
            return self._map_cache
        info = self._build_map()
        self._map_cache, self._map_cache_key = info, cache_key
        return info

    def _events(self) -> tuple[list[tuple[int, int, int, int, int]], list[tuple[int, int]], list[bytes]]:
        """(warps (y, x, index, group, num), sign cells (x, y), object events) of the current map."""
        bank = self.ram8("wMapScriptsBank")
        pointer = int.from_bytes(self.ram("wMapEventsPointer", 2), "little")
        data = self.rom_bytes(bank, pointer, 0x400)
        cursor = 2  # filler
        warps = []
        for _ in range(min(data[cursor], 40)):
            entry = data[cursor + 1: cursor + 6]
            warps.append((entry[0], entry[1], entry[2], entry[3], entry[4]))
            cursor += 5
        cursor += 1
        cursor += 1 + 8 * data[cursor]  # coord events
        signs = []
        count = data[cursor]
        for index in range(min(count, 40)):
            y, x = data[cursor + 1 + 5 * index], data[cursor + 2 + 5 * index]
            signs.append((x, y))
        cursor += 1 + 5 * count
        objects = [data[cursor + 1 + 13 * i: cursor + 14 + 13 * i] for i in range(min(data[cursor], 16))]
        return warps, signs, objects

    def _build_map(self) -> MapInfo:
        key = self.position()[0]
        height_blocks, width_blocks = self.ram8("wMapHeight"), self.ram8("wMapWidth")
        width, height = 2 * width_blocks, 2 * height_blocks
        stride = width_blocks + 6
        blocks = self.read(SYM["wOverworldMapBlocks"], stride * (height_blocks + 6))
        tileset = self.ram("wTileset", 9)
        coll_bank, coll_ptr = tileset[6], int.from_bytes(tileset[7:9], "little")
        grid = np.full((height, width), WALL, dtype=np.int8)
        for cy in range(height):
            for cx in range(width):
                block = blocks[(cy // 2 + 3) * stride + cx // 2 + 3]
                value = self.rom_bytes(coll_bank, coll_ptr + 4 * block + (cy % 2) * 2 + (cx % 2), 1)
                grid[cy, cx] = classify_collision(value[0] if value else 0x07)
        warp_events, signs, _ = self._events()
        warps = []
        for y, x, dest_index, group, number in warp_events:
            dest: MapKey | None = None if group == 0xFF else (group, number)
            warps.append(Warp(x=x, y=y, dest_map=dest, dest_index=dest_index))
            if 0 <= x < width and 0 <= y < height:
                grid[y, x] = WARP_CELL
        connections = []
        mask = self.ram8("wMapConnections")
        for bit, name, slot in ((0x08, "up", 0), (0x04, "down", 1), (0x02, "left", 2), (0x01, "right", 3)):
            if mask & bit:
                group, number = self.ram("wNorthMapConnection", 2, 12 * slot)
                connections.append(Connection(direction=name, dest_map=(group, number)))  # type: ignore[arg-type]
        environment = self.ram8("wEnvironment")
        outdoor = environment in OUTDOOR_ENVIRONMENTS
        return MapInfo(key=key, width=width, height=height, grid=grid, warps=warps, connections=connections,
                       signs=signs, tileset=self.ram8("wMapTileset"), outdoor=outdoor,
                       name=self.map_name(key), ledge_sideways=True)

    def npcs(self) -> list[Npc]:
        out = []
        objects = self.ram("wMapObjects", 16 * 16)
        for slot in range(1, NUM_OBJECT_STRUCTS):
            raw = self.ram("wPlayerStruct", OBJECT_STRUCT_SIZE, OBJECT_STRUCT_SIZE * slot)
            if raw[0] == 0:
                continue
            index = raw[1]
            obj = objects[16 * index: 16 * index + 16] if index < 16 else b"\x00" * 16
            # OBJECTTYPE_ITEMBALL, or any Poke Ball sprite (Elm's starter balls are script objects).
            is_item = (obj[8] & 0x0F) == 1 or raw[0] == SPRITE_POKE_BALL
            out.append(Npc(index=index, x=raw[16] - 4, y=raw[17] - 4, sprite=raw[0], visible=True,
                           moving=obj[4] not in (0x00, 0x01, 0x05, 0x06, 0x07, 0x08), is_item=is_item))
        return out

    # ------------------------------------------------------------------ snapshot
    def snapshot(self) -> Snapshot:
        key, x, y = self.position()
        screen = self.screen()
        battle = self.battle()
        mode: Mode
        if battle is not None:
            mode = "battle"
        elif screen.naming:
            mode = "naming"
        elif screen.menu is not None:
            mode = "menu"
        elif screen.textbox:
            mode = "text"
        else:
            mode = "overworld"
        return Snapshot(frame=self.frame_count, map=key, x=x, y=y, facing=self.facing(),
                        mode=mode, screen=screen, party=self.party(), battle=battle, badges=self.badges(),
                        money=self.money(), bag=self.bag(), event_flags=self.event_flag_count(),
                        dex_owned=self.dex_owned(), walking=self.is_walking(), joy_locked=self.joy_locked())
