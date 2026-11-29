"""Read-only view of the PC boxes (``gPokemonStoragePtr``).

Gift Pokemon (Silph Co.'s Lapras, the Hoenn starters' trades, ...) are sent to
the PC when the party is full. The scripts still set their completion flag, so
campaign evidence about "owning" a species must look beyond the party.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import cast

from core.bridge.ffi_mgba import GBABridgeProtocol
from core.bridge.gba_structs import PartyPokemonStruct, decrypt_party_pokemon
from core.game_data import Game, load_symbols

BOX_COUNT, BOX_SLOTS, BOX_MON_SIZE = 14, 30, 80
BOXES_OFFSET = 4  # ``u8 currentBox`` padded to the BoxPokemon alignment (both games)
_EWRAM = range(0x02000000, 0x02040000)


@lru_cache(maxsize=2)
def _storage_pointer_address(game: str) -> int:
    return load_symbols(cast(Game, game))["gPokemonStoragePtr"].address


@dataclass(frozen=True)
class StoredMon:
    """One valid, non-egg Pokemon in a PC box (``slot`` is the 6x5 grid index, row-major)."""
    box: int
    slot: int
    species: int
    pid: int
    experience: int
    moves: tuple[int, ...]


def _storage_base(bridge: GBABridgeProtocol) -> int | None:
    """EWRAM address of ``gPokemonStorage`` (None when the pointer is not set up)."""
    try:
        pointer = bridge.read_u32(_storage_pointer_address(bridge.memory_map.game))
    except (KeyError, ValueError, OSError):
        return None
    if pointer not in _EWRAM or pointer + BOXES_OFFSET + BOX_COUNT * BOX_SLOTS * BOX_MON_SIZE > 0x02040000:
        return None
    return pointer


def stored_pokemon(bridge: GBABridgeProtocol) -> list[StoredMon]:
    """Every valid, non-egg stored Pokemon with its box and slot (empty if unreadable)."""
    pointer = _storage_base(bridge)
    if pointer is None:
        return []
    try:
        raw = bridge.read_memory(pointer + BOXES_OFFSET, BOX_COUNT * BOX_SLOTS * BOX_MON_SIZE)
    except (KeyError, ValueError, OSError):
        return []
    found: list[StoredMon] = []
    for index in range(BOX_COUNT * BOX_SLOTS):
        slot = raw[index * BOX_MON_SIZE:(index + 1) * BOX_MON_SIZE]
        if not any(slot[:4]):
            continue
        mon = decrypt_party_pokemon(PartyPokemonStruct.from_buffer_copy(slot + bytes(20)))
        if mon["valid_checksum"] and not mon["is_egg"] and int(mon["species"]) > 0:
            found.append(StoredMon(index // BOX_SLOTS, index % BOX_SLOTS, int(mon["species"]), int(mon["pid"]),
                                   int(mon["experience"]), tuple(int(move) for move in mon["moves"])))
    return found


def current_box(bridge: GBABridgeProtocol) -> int | None:
    """``currentBox`` (first byte of the storage struct), or None when unreadable."""
    pointer = _storage_base(bridge)
    if pointer is None:
        return None
    try:
        value = bridge.read_u8(pointer)
    except (KeyError, ValueError, OSError):
        return None
    return value if value < BOX_COUNT else None


def stored_species(bridge: GBABridgeProtocol) -> frozenset[int]:
    """Species of every valid, non-egg Pokemon in the PC boxes (empty if unreadable)."""
    return frozenset(mon.species for mon in stored_pokemon(bridge))


def box_free_slots(bridge: GBABridgeProtocol, box: int) -> int | None:
    """Empty slots in one box (None when unreadable)."""
    pointer = _storage_base(bridge)
    if pointer is None or not 0 <= box < BOX_COUNT:
        return None
    try:
        raw = bridge.read_memory(pointer + BOXES_OFFSET + box * BOX_SLOTS * BOX_MON_SIZE, BOX_SLOTS * BOX_MON_SIZE)
    except (KeyError, ValueError, OSError):
        return None
    return sum(1 for slot in range(BOX_SLOTS) if not any(raw[slot * BOX_MON_SIZE:slot * BOX_MON_SIZE + 4]))
