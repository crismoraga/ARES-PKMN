"""Per-generation BattleView builders (ares_u/brain/views.py)."""
from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from ares_u.brain.api import type_multiplier
from ares_u.brain.brain import BattleBrain
from ares_u.brain.views import (battle_view, gen4_mon_view, gen4_move_view, generation_types, honest_enemy,
                                load_gen4_dex, mon_view, move_view, normalize_stats, normalize_status,
                                type_from_index)


def test_types_filtered_per_generation() -> None:
    assert generation_types(1, ["electric", "steel"]) == ("electric",)        # Magnemite, Gen 1
    assert generation_types(2, ["electric", "steel"]) == ("electric", "steel")
    assert generation_types(4, ["fairy"]) == ("normal",)                      # Clefairy before Gen 6
    assert generation_types(4, ["fairy", "flying"]) == ("normal", "flying")   # Togekiss
    assert generation_types(4, ["water", "fairy"]) == ("water",)              # Marill
    assert generation_types(6, ["water", "fairy"]) == ("water", "fairy")
    assert generation_types(1, ["dark"]) == ("normal",)
    assert generation_types(3, ["Fire", "fire"]) == ("fire",)


def test_raw_type_ids_differ_between_generations() -> None:
    assert type_from_index(1, 20) == "fire" and type_from_index(2, 27) == "dark"
    assert type_from_index(1, 27) == "???"   # no Dark type in Gen 1
    assert type_from_index(3, 10) == "fire" and type_from_index(4, 17) == "dark"
    assert generation_types(1, [23, 9]) == ("electric",)


def test_status_and_stats_normalization() -> None:
    assert normalize_status("PSN") == "psn" and normalize_status("asleep") == "slp"
    assert normalize_status(0x80 | 0x08) == "tox" and normalize_status(3) == "slp" and normalize_status(None) == ""
    with pytest.raises(ValueError):
        normalize_status("confused")
    assert normalize_stats(1, {"atk": 50, "def": 40, "spc": 60, "spe": 70}) == \
        {"atk": 50, "def": 40, "spa": 60, "spd": 60, "spe": 70}
    with pytest.raises(ValueError):
        normalize_stats(3, {"atk": 1})


def test_move_category_rules() -> None:
    assert move_view(1, "FLAMETHROWER", "fire", 95, 100, 15).category == "special"
    assert move_view(3, "BITE", "dark", 60, 100, 25, move_id=44).gen3_move_id == 44
    gen4 = move_view(4, "SHADOW CLAW", "ghost", 70, 100, 15, category="physical", move_id=421)
    assert gen4.category == "physical" and gen4.gen3_move_id is None
    with pytest.raises(ValueError):
        move_view(4, "SHADOW CLAW", "ghost", 70, 100, 15)


def test_gen1_chart_is_used_through_the_view() -> None:
    lick = move_view(1, "LICK", "ghost", 20, 100, 30)
    alakazam = mon_view(1, "ALAKAZAM", 65, 30, 80, 80, ["psychic"])
    assert type_multiplier(1, lick.type, alakazam.types) == 0.0   # RBY Ghost -> Psychic bug
    assert type_multiplier(2, lick.type, alakazam.types) == 2.0


def _gen1_view() -> object:
    tackle = move_view(1, "TACKLE", "normal", 35, 95, 35, move_id=33)
    ember = move_view(1, "EMBER", "fire", 40, 100, 25, move_id=52)
    me = mon_view(1, "CHARMANDER", 4, 12, 30, 33, ["fire"], moves=[tackle, ember],
                  stats={"atk": 20, "def": 18, "spc": 22, "spe": 25})
    bench = mon_view(1, "PIDGEY", 16, 9, 0, 28, ["normal", "flying"], moves=[tackle],
                     stats={"atk": 15, "def": 14, "spc": 13, "spe": 20})
    foe = honest_enemy(mon_view(1, "ODDISH", 43, 11, 25, 31, ["grass", "poison"], moves=[tackle],
                                stats={"atk": 15, "def": 18, "spc": 25, "spe": 12}))
    return battle_view("red", 1, me, foe, [me, bench], 0, is_wild=True)


def test_battle_view_defaults_and_brain_choice() -> None:
    view = _gen1_view()
    assert view.can_switch is False          # the only bench member has fainted
    assert view.can_run is True and view.enemy.stats is None and view.enemy.moves == []
    choice = BattleBrain("strategy").choose(view)
    assert (choice.kind, choice.index) == ("move", 1)   # Ember on Grass/Poison
    with pytest.raises(ValueError):
        battle_view("red", 1, view.me, view.enemy, view.party, 5, is_wild=True)


@dataclass
class _Gen4Mon:
    species: int
    level: int
    hp: int
    max_hp: int
    moves: tuple[int, int, int, int]
    pp: tuple[int, int, int, int]
    status: int = 0
    stats: dict[str, int] = field(default_factory=dict)


def test_gen4_mon_view_from_dex() -> None:
    dex = load_gen4_dex()
    assert gen4_move_view(0, 0, dex) is None
    pound = gen4_move_view(1, 35, dex)
    assert pound is not None and pound.name == "POUND" and pound.category == "physical"
    mon = _Gen4Mon(1, 10, 20, 31, (1, 0, 0, 0), (30, 0, 0, 0), 0x10,
                   {"atk": 15, "def": 15, "spe": 14, "spa": 18, "spd": 18})
    view = gen4_mon_view(mon, dex)
    assert view.species == "BULBASAUR" and view.types == ("grass", "poison") and view.status == "brn"
    assert [move.name for move in view.moves] == ["POUND"] and view.stats is not None
    assert gen4_mon_view(mon, dex, honest=True).stats is None
