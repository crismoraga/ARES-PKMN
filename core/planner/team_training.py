"""Balanced team leveling: who leads in the field and who carries a wild fight.

Switch-in training (a standard Gen 3 technique): the under-levelled trainee
leads, and on turn 0 it is switched for the strongest healthy member (the
carrier). Both count as participants, so the trainee earns half the battle XP
without ever acting or taking a hit (a switch resolves before the wild
Pokemon's move). Outside training the carrier leads, so story and trainer
battles open with the strongest Pokemon. Everything here reads the decrypted
party only; the reorder itself goes through the native party menu.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

TRAINEE_GAP = 5  # a member this many levels under the carrier is trained
CARRIER_MIN_HP = 0.5  # the carrier takes the turn-0 hit; below this it does not carry


def _healthy(party: Sequence[Mapping[str, Any]]) -> list[tuple[int, Mapping[str, Any]]]:
    return [(index, mon) for index, mon in enumerate(party)
            if not bool(mon.get("is_egg", False)) and int(mon.get("hp", 0)) > 0]


def carrier_index(party: Sequence[Mapping[str, Any]]) -> int | None:
    """Strongest healthy member fit to absorb the switch-in hit (None if unfit)."""
    healthy = _healthy(party)
    if not healthy:
        return None
    index, mon = max(healthy, key=lambda entry: (int(entry[1]["level"]), int(entry[1]["maxHP"]), -entry[0]))
    if int(mon["hp"]) < CARRIER_MIN_HP * max(1, int(mon["maxHP"])):
        return None
    return index


def trainee_index(party: Sequence[Mapping[str, Any]]) -> int | None:
    """Lowest-level healthy member at least TRAINEE_GAP levels under a fit carrier."""
    carrier = carrier_index(party)
    if carrier is None:
        return None
    ceiling = int(party[carrier]["level"]) - TRAINEE_GAP
    trainees = [(index, mon) for index, mon in _healthy(party)
                if index != carrier and int(mon["level"]) <= ceiling]
    if not trainees:
        return None
    return min(trainees, key=lambda entry: (int(entry[1]["level"]), entry[0]))[0]


def desired_lead(party: Sequence[Mapping[str, Any]], training: bool) -> int | None:
    """Party slot that should lead now, or None to keep the current order."""
    if not _healthy(party):
        return None
    desired = trainee_index(party) if training else None
    if desired is None:
        healthy = _healthy(party)
        desired = max(healthy, key=lambda entry: (int(entry[1]["level"]), int(entry[1]["maxHP"]), -entry[0]))[0]
        if int(party[0].get("hp", 0)) > 0 and not bool(party[0].get("is_egg", False)) and \
                int(party[0]["level"]) >= int(party[desired]["level"]):
            return None  # an equally strong healthy lead is fine
    return None if desired == 0 else desired


def switch_in_target(party: Sequence[Mapping[str, Any]], active_index: int) -> int | None:
    """Turn-0 carrier for a training wild battle led by a trainee (None = fight normally)."""
    if not 0 <= active_index < len(party):
        return None
    carrier = carrier_index(party)
    if carrier is None or carrier == active_index:
        return None
    if int(party[active_index]["level"]) > int(party[carrier]["level"]) - TRAINEE_GAP:
        return None
    return carrier
