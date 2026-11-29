"""FireRed LAPRAS_GIFT: a full party sends the gift Lapras to the PC.

Regression for the 6 hour stall at Silph Co. 7F (map 1/53, x=0): with six
Pokemon in the party the employee's script runs ``ReceiveLaprasPC`` and sets
FLAG_GOT_LAPRAS_FROM_SILPH, but the milestone also demanded Lapras in the
*party*. It therefore never completed, and the agent kept re-talking to the
employee ("already got") until every recovery and rewind was spent.
"""
from __future__ import annotations

import struct
from collections.abc import Iterator

import pytest

from core.bridge.gba_structs import encrypt_party_pokemon
from core.bridge.synthetic_gba_silicon import SyntheticGBASiliconBridge
from core.pc_storage import BOXES_OFFSET, BOX_MON_SIZE, BOX_SLOTS, stored_species
from core.planner.htn_planner import CampaignMilestone, HTNCampaignPlanner

LAPRAS, FLAG_GOT_LAPRAS = 131, 0x246
STORAGE = 0x0202932C  # where the real FireRed run keeps gPokemonStorage
STORAGE_POINTER = 0x03005010  # gPokemonStoragePtr


def _mon(species: int, pid: int, *, egg: bool = False) -> dict[str, object]:
    return {"species": species, "pid": pid, "otid": 777, "level": 25, "hp": 50, "maxHP": 50, "attack": 30,
            "defense": 30, "speed": 30, "spAttack": 30, "spDefense": 30, "moves": [33, 0, 0, 0],
            "pp": [35, 0, 0, 0], "ivs": [15] * 6, "evs": [0] * 6, "friendship": 70, "is_egg": egg}


def _store(bridge: SyntheticGBASiliconBridge, box: int, slot: int, mon: dict[str, object]) -> None:
    bridge.write_memory(STORAGE_POINTER, struct.pack("<I", STORAGE))
    index = box * BOX_SLOTS + slot
    bridge.write_memory(STORAGE + BOXES_OFFSET + index * BOX_MON_SIZE,
                        bytes(encrypt_party_pokemon(mon))[:BOX_MON_SIZE])


@pytest.fixture
def bridge() -> Iterator[SyntheticGBASiliconBridge]:
    bridge = SyntheticGBASiliconBridge()
    try:
        yield bridge
    finally:
        bridge.close()


def _gift() -> CampaignMilestone:
    return next(task for task in HTNCampaignPlanner().campaign_dag if task.milestone_id == "LAPRAS_GIFT")


FULL_PARTY = [{"species": species} for species in (3, 12, 15, 16, 19, 35)]


def test_lapras_in_the_pc_completes_the_gift(bridge: SyntheticGBASiliconBridge) -> None:
    gift = _gift()
    bridge.set_event_flag(FLAG_GOT_LAPRAS, True)
    assert not gift.complete(bridge, FULL_PARTY)  # nothing stored yet
    _store(bridge, 0, 4, _mon(LAPRAS, 0x1234ABCD))
    assert stored_species(bridge) == {LAPRAS}
    assert gift.complete(bridge, FULL_PARTY)


def test_the_flag_is_still_required(bridge: SyntheticGBASiliconBridge) -> None:
    _store(bridge, 13, 29, _mon(LAPRAS, 99))  # last slot of the last box
    assert LAPRAS in stored_species(bridge)
    assert not _gift().complete(bridge, FULL_PARTY)


def test_other_stored_species_and_eggs_do_not_count(bridge: SyntheticGBASiliconBridge) -> None:
    bridge.set_event_flag(FLAG_GOT_LAPRAS, True)
    _store(bridge, 0, 0, _mon(41, 5))
    _store(bridge, 0, 1, _mon(LAPRAS, 6, egg=True))
    assert stored_species(bridge) == {41}
    assert not _gift().complete(bridge, FULL_PARTY)


def test_unreadable_storage_pointer_is_empty(bridge: SyntheticGBASiliconBridge) -> None:
    bridge.write_memory(STORAGE_POINTER, struct.pack("<I", 0))
    assert stored_species(bridge) == frozenset()
    bridge.write_memory(STORAGE_POINTER, struct.pack("<I", 0x0203FF00))  # box area would run off EWRAM
    assert stored_species(bridge) == frozenset()


def test_the_party_still_counts_without_the_pc(bridge: SyntheticGBASiliconBridge) -> None:
    bridge.set_event_flag(FLAG_GOT_LAPRAS, True)
    assert _gift().complete(bridge, [{"species": 1}, {"species": LAPRAS}])
