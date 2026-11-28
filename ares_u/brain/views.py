"""Stable ``BattleView`` builders for every generation the team plays (Gen 1, 2, 3 and 4).

Adapters (the universal Gen-1/2 player, the Gen-4 NDS driver, future ones) should build their
views through these helpers instead of filling ``api`` dataclasses by hand, so that the per-
generation rules live in one place:

* Types: canonical lowercase names, filtered to the generation's own type table (Gen 1: 15
  types, Gen 2-5: 17, Gen 6+: 18). A type the generation does not have is dropped (Magnemite is
  pure Electric in Gen 1); retyped Fairy species keep their pre-Gen-6 typing (Clefairy -> Normal,
  Togekiss Fairy/Flying -> Normal/Flying, Marill Water/Fairy -> Water). Raw RAM type ids are
  accepted through ``type_from_index`` (Gen 1/2 ids differ from the Gen 3/4 ones).
* Damage category: by type in Gen 1-3, by move from Gen 4 on (a Gen-4 move without a declared
  category is rejected, because guessing it silently would corrupt every damage estimate).
* Stats: keys ``atk def spa spd spe``; Gen 1's single Special (``spc``) fills both ``spa`` and
  ``spd``.
* Status: ``api.STATUSES`` names; common aliases (``"PSN"``, ``"poisoned"``, ``"sleep"``, ``"TOX"``)
  and Gen-3/4 status bit fields are accepted.
* HP is clamped to ``[0, max_hp]``; the enemy is honest by default (no exact stats, only revealed
  moves).

Gen-4 convenience: ``gen4_mon_view(pokemon, dex)`` turns an ``ares_u.gen4.pkm.Pokemon`` plus the
shipped ``ares_u/gen4/gen4_dex.json`` (``load_gen4_dex``) into a ``MonView``.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from .api import (GEN3_INDEX_TYPE, STATUSES, BattleView, MonView, MoveView, canonical_type, category_for,
                  types_of_generation)

STAT_KEYS = ("atk", "def", "spa", "spd", "spe")

# Gen 1 and Gen 2 cartridges number types with gaps (the special types start at 0x14).
GEN12_INDEX_TYPE: dict[int, str] = {0: "normal", 1: "fighting", 2: "flying", 3: "poison", 4: "ground", 5: "rock",
                                    7: "bug", 8: "ghost", 9: "steel", 20: "fire", 21: "water", 22: "grass",
                                    23: "electric", 24: "psychic", 25: "ice", 26: "dragon", 27: "dark"}

_STATUS_ALIASES: dict[str, str] = {
    "": "", "ok": "", "none": "", "healthy": "",
    "par": "par", "paralysis": "par", "paralyzed": "par", "paralysed": "par", "prz": "par",
    "slp": "slp", "sleep": "slp", "asleep": "slp",
    "psn": "psn", "poison": "psn", "poisoned": "psn",
    "tox": "tox", "toxic": "tox", "badly_poisoned": "tox",
    "brn": "brn", "burn": "brn", "burned": "brn", "burnt": "brn",
    "frz": "frz", "freeze": "frz", "frozen": "frz",
}


def generation_of(generation: int) -> int:
    value = int(generation)
    if not 1 <= value <= 9:
        raise ValueError(f"unsupported generation {generation!r}")
    return value


def type_from_index(generation: int, index: int) -> str:
    """Type name of a raw RAM type id (``"???"`` for an unknown id)."""
    table = GEN12_INDEX_TYPE if generation_of(generation) <= 2 else GEN3_INDEX_TYPE
    name = table.get(int(index), "???")
    return name if name in types_of_generation(generation) else "???"


def generation_types(generation: int, types: Iterable[str | int]) -> tuple[str, ...]:
    """Canonical, de-duplicated types valid in ``generation`` (never empty: falls back to Normal)."""
    allowed = types_of_generation(generation_of(generation))
    names = [type_from_index(generation, item) if isinstance(item, int) else canonical_type(str(item))
             for item in types]
    names = list(dict.fromkeys(name for name in names if name and name != "???"))
    kept = [name for name in names if name in allowed]
    if "fairy" in names and "fairy" not in allowed and (not kept or kept == ["flying"]):
        kept.insert(0, "normal")  # pre-Gen-6 typing of the retyped Fairy species
    return tuple(kept[:2]) or ("normal",)


def normalize_status(status: str | int | None) -> str:
    """``api.STATUSES`` name from a name/alias or a Gen-3/4 status bit field."""
    if status is None:
        return ""
    if isinstance(status, int):
        if status & 0x7:
            return "slp"
        if status & 0x80:
            return "tox"
        for bit, name in ((0x08, "psn"), (0x10, "brn"), (0x20, "frz"), (0x40, "par")):
            if status & bit:
                return name
        return ""
    key = str(status).strip().lower().replace(" ", "_").replace("-", "_")
    value = _STATUS_ALIASES.get(key)
    if value is None:
        raise ValueError(f"unknown status {status!r}")
    assert value in STATUSES
    return value


def normalize_stats(generation: int, stats: Mapping[str, int] | None) -> dict[str, int] | None:
    """``atk def spa spd spe`` dict (Gen 1 ``spc`` -> both specials); ``None`` stays ``None``."""
    if not stats:
        return None
    raw = {str(key).lower(): int(value) for key, value in stats.items()}
    aliases = {"attack": "atk", "defense": "def", "defence": "def", "speed": "spe", "spatk": "spa",
               "spattack": "spa", "spdef": "spd", "spdefense": "spd", "special": "spc"}
    raw = {aliases.get(key, key): value for key, value in raw.items()}
    if "spc" in raw:
        raw.setdefault("spa", raw["spc"])
        raw.setdefault("spd", raw["spc"])
    missing = [key for key in STAT_KEYS if key not in raw]
    if missing:
        raise ValueError(f"stats missing {missing}")
    return {key: max(1, raw[key]) for key in STAT_KEYS}


def move_view(generation: int, name: str, move_type: str | int, power: int, accuracy: int, pp: int, *,
              category: str | None = None, max_pp: int | None = None, move_id: int | None = None,
              priority: int | None = None) -> MoveView:
    """One move slot. ``move_id`` is passed as ``gen3_move_id`` only where ids coincide (Gen 1-3)."""
    gen = generation_of(generation)
    kind = generation_types(gen, [move_type])[0] if move_type not in ("", "???") else "normal"
    if gen >= 4 and category not in ("physical", "special", "status"):
        raise ValueError(f"Gen {gen} move {name!r} needs a declared category, got {category!r}")
    resolved = category_for(kind, int(power), gen, category)
    return MoveView(name=str(name), type=kind, power=max(0, int(power)), accuracy=max(0, int(accuracy)),
                    pp=max(0, int(pp)), category=resolved, gen3_move_id=move_id if gen <= 3 else None,
                    max_pp=max_pp, priority=priority)


def mon_view(generation: int, species: str, national_dex: int, level: int, hp: int, max_hp: int,
             types: Iterable[str | int], *, status: str | int | None = "", moves: Sequence[MoveView] = (),
             stats: Mapping[str, int] | None = None, stages: Mapping[str, int] | None = None,
             ability: str = "", item: str = "") -> MonView:
    gen = generation_of(generation)
    top = max(1, int(max_hp))
    clean_stages = None if stages is None else {str(key): max(-6, min(6, int(value))) for key, value in stages.items()}
    return MonView(species=str(species), national_dex=int(national_dex), level=max(1, min(100, int(level))),
                   hp=max(0, min(top, int(hp))), max_hp=top, types=generation_types(gen, types),
                   status=normalize_status(status), moves=list(moves), stats=normalize_stats(gen, stats),
                   stages=clean_stages, ability=ability if gen >= 3 else "", item=item if gen >= 2 else "")


def honest_enemy(mon: MonView, revealed: Iterable[str] = ()) -> MonView:
    """Public information only: no exact stats, only the moves whose names were revealed."""
    keep = {name.upper() for name in revealed}
    return MonView(species=mon.species, national_dex=mon.national_dex, level=mon.level, hp=mon.hp,
                   max_hp=mon.max_hp, types=mon.types, status=mon.status,
                   moves=[move for move in mon.moves if move.name.upper() in keep], stats=None,
                   stages=mon.stages, ability="", item="")


def battle_view(game: str, generation: int, me: MonView, enemy: MonView, party: Sequence[MonView],
                active_index: int, *, is_wild: bool, can_switch: bool | None = None, can_run: bool | None = None,
                turn: int = 0, enemy_remaining: int | None = None, weather: str = "",
                legal_moves: Sequence[int] | None = None) -> BattleView:
    """Assemble a ``BattleView``; ``party[active_index]`` is replaced by ``me`` (the in-battle copy).

    ``can_switch`` defaults to "another party member can fight", ``can_run`` to ``is_wild``.
    """
    gen = generation_of(generation)
    members = list(party)
    if not members:
        members, active_index = [me], 0
    if not 0 <= active_index < len(members):
        raise ValueError(f"active_index {active_index} outside the party of {len(members)}")
    members[active_index] = me
    bench = any(mon.hp > 0 for index, mon in enumerate(members) if index != active_index)
    legal = None if legal_moves is None else tuple(slot for slot in legal_moves if 0 <= slot < len(me.moves))
    return BattleView(game=str(game), generation=gen, me=me, enemy=enemy, party=members, active_index=active_index,
                      is_wild=bool(is_wild), can_switch=bench if can_switch is None else bool(can_switch) and bench,
                      can_run=bool(is_wild) if can_run is None else bool(can_run), turn=max(0, int(turn)),
                      enemy_remaining=enemy_remaining, weather=weather if gen >= 2 else "", legal_moves=legal)


# ----------------------------------------------------------------------------- Gen 4 (NDS) helpers
GEN4_DEX = Path(__file__).resolve().parents[1] / "gen4" / "gen4_dex.json"


@lru_cache(maxsize=2)
def load_gen4_dex(path: str = str(GEN4_DEX)) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return data


def gen4_move_view(move_id: int, pp: int, dex: Mapping[str, Any] | None = None) -> MoveView | None:
    """Move slot from the Gen-4 dex (``None`` for an empty slot or an id outside the table)."""
    table = (dex or load_gen4_dex())["moves"]
    if move_id <= 0 or move_id >= len(table):
        return None
    name_en, _, move_type, power, accuracy, max_pp, category, priority, _ = table[move_id]
    return move_view(4, str(name_en), str(move_type), int(power), int(accuracy), pp, category=str(category),
                     max_pp=int(max_pp), priority=int(priority))


def gen4_mon_view(pokemon: Any, dex: Mapping[str, Any] | None = None, *, honest: bool = False,
                  status: str | int | None = None) -> MonView:
    """``ares_u.gen4.pkm.Pokemon`` -> ``MonView`` (species ids are national numbers in Gen 4)."""
    data = dex or load_gen4_dex()
    species = data["species"]
    number = int(pokemon.species)
    name, type1, type2 = (species[number][:3] if 0 < number < len(species) else ("?", "normal", "normal"))
    moves = [view for view in (gen4_move_view(int(move), int(pp), data) for move, pp in zip(pokemon.moves, pokemon.pp))
             if view is not None]
    mon = mon_view(4, str(name), number, int(pokemon.level), int(pokemon.hp), int(pokemon.max_hp), (type1, type2),
                   status=pokemon.status if status is None else status, moves=moves,
                   stats=dict(pokemon.stats) if pokemon.stats else None)
    return honest_enemy(mon) if honest else mon


__all__ = ["GEN12_INDEX_TYPE", "GEN4_DEX", "STAT_KEYS", "battle_view", "gen4_mon_view", "gen4_move_view",
           "generation_of", "generation_types", "honest_enemy", "load_gen4_dex", "mon_view", "move_view",
           "normalize_stats", "normalize_status", "type_from_index"]
