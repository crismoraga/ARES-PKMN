"""Scripted wild battles (FR ghost Marowak, legendaries) are never skipped by a story escape."""
from __future__ import annotations

from types import SimpleNamespace

from core.orchestrator import scripted_wild_battle


class _Bridge:
    def __init__(self, flags: int) -> None:
        self.flags = flags
        self.memory_map = SimpleNamespace(battle_flags=0x1234)

    def read_u32(self, address: int) -> int:
        assert address == 0x1234
        return self.flags


def test_random_wild_battle_is_optional() -> None:
    assert not scripted_wild_battle(_Bridge(1 << 2))  # IS_MASTER only


def test_firered_marowak_ghost_with_silph_scope_is_scripted() -> None:
    # StartMarowakBattle: BATTLE_TYPE_GHOST | BATTLE_TYPE_GHOST_UNVEILED (+ IS_MASTER)
    assert scripted_wild_battle(_Bridge((1 << 15) | (1 << 13) | (1 << 2)))


def test_legendary_and_regi_are_scripted() -> None:
    assert scripted_wild_battle(_Bridge(1 << 18))
    assert scripted_wild_battle(_Bridge(1 << 14))
    assert scripted_wild_battle(_Bridge(1 << 17))


def test_trainer_battles_are_not_wild() -> None:
    # Emerald two-opponent trainer battles reuse bit 15.
    assert not scripted_wild_battle(_Bridge((1 << 15) | 8))


def test_unreadable_bridge_is_not_scripted() -> None:
    assert not scripted_wild_battle(object())


def test_multichoice_menu_is_held_between_cursor_steps() -> None:
    from core.field_controls import choice_menu_open

    assert choice_menu_open({"Task_HandleMultichoiceInput", "Task_RunTimeBasedEvents"})
    assert not choice_menu_open({"Task_RunTimeBasedEvents"})
    assert not choice_menu_open({"Task_HandleYesNoInput"})  # yes/no keeps its old cadence


def test_same_map_reentry_edge_is_spent_on_arrival() -> None:
    from core.navigation.warp_topology import WarpTransition
    from core.orchestrator import reentry_edge_used

    gym = (8, 1)
    door = WarpTransition(gym, gym, (1, 105), (7, 85), kind="script")
    assert not reentry_edge_used(door, (1, 106))
    assert reentry_edge_used(door, (7, 85))
    exit_edge = WarpTransition(gym, (0, 0), (4, 111), (15, 8))
    assert not reentry_edge_used(exit_edge, (15, 8))
