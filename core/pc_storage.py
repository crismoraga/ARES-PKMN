"""Read-only view of the PC boxes (``gPokemonStoragePtr``).

Gift Pokemon (Silph Co.'s Lapras, the Hoenn starters' trades, ...) are sent to
the PC when the party is full. The scripts still set their completion flag, so
campaign evidence about "owning" a species must look beyond the party.
"""
from __future__ import annotations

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


def stored_species(bridge: GBABridgeProtocol) -> frozenset[int]:
    """Species of every valid, non-egg Pokemon in the PC boxes (empty if unreadable)."""
    try:
        pointer = bridge.read_u32(_storage_pointer_address(bridge.memory_map.game))
        if pointer not in _EWRAM or pointer + BOXES_OFFSET + BOX_COUNT * BOX_SLOTS * BOX_MON_SIZE > 0x02040000:
            return frozenset()
        raw = bridge.read_memory(pointer + BOXES_OFFSET, BOX_COUNT * BOX_SLOTS * BOX_MON_SIZE)
    except (KeyError, ValueError, OSError):
        return frozenset()
    species: set[int] = set()
    for index in range(BOX_COUNT * BOX_SLOTS):
        slot = raw[index * BOX_MON_SIZE:(index + 1) * BOX_MON_SIZE]
        if not any(slot[:4]):
            continue
        mon = decrypt_party_pokemon(PartyPokemonStruct.from_buffer_copy(slot + bytes(20)))
        if mon["valid_checksum"] and not mon["is_egg"] and int(mon["species"]) > 0:
            species.add(int(mon["species"]))
    return frozenset(species)
