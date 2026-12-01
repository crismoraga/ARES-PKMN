"""Gen-3 campaign adapter: mGBA bridge (FireRed/Emerald RAM) -> ``BattleView`` -> ``BattleDecision``.

``core.orchestrator.AresOrchestrator.choose_battle_decision`` calls ``learned_battle_decision`` when
``ARES_BATTLE_BRAIN=learned`` (the default, see ``brain_mode``). The function returns ``None`` to hand
the turn to the analytic heuristic in the situations the brain does not own: wild doubles and double-
battle replacements (trainer doubles get a per-slot move and target, ``_doubles_decision``), captures the
campaign wants, story escapes (the heuristic knows the directives and the bag) and a brain choice
of ``run``/``item``. Any exception is caught by the caller, which logs ``battle_brain_fallback`` and
runs the heuristic, so a bad read can never stall a battle.

Honesty: the enemy is described with public information only (species, level, HP fraction, types,
status, stat stages and the moves it has used, from ``OpponentKnowledge``); ``stats=None`` lets the
brain estimate the hidden stats from base stats and level.

Pure helpers (``status_of``, ``stages_of``, ``mon_from_battler``, ``mon_from_party``, ``build_view``,
``decision_from_choice``) need no emulator and are unit-tested with a fake catalog.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any, Protocol, Sequence

from .api import GEN3_INDEX_TYPE, BattleView, BrainChoice, MonView, MoveView, category_for
from .strategy import national_number

ENV = "ARES_BATTLE_BRAIN"
DEFAULT_MODE = "learned"  # stronger per artifacts/brain/report.md (paired Stadium evaluation)
# Gen-3 statStages order: hp, atk, def, spe, spa, spd, acc, eva (6 = neutral)
_STAGE_KEYS = (None, "atk", "def", "spe", "spa", "spd", "acc", "eva")
_ESCAPE_MODES = ("EXECUTE_MILESTONE", "TEACH_FIELD_MOVE", "HEAL_POKECENTER")
# Gen-3 moves that also hit the user's partner in a double battle (Surf does not, from Gen 3 on).
SPREAD_HITS_ALLY = frozenset({"EARTHQUAKE", "MAGNITUDE", "EXPLOSION", "SELFDESTRUCT", "SELF-DESTRUCT"})
ALLY_HIT_PENALTY = 0.2


class Catalog(Protocol):
    def species(self, species_id: int) -> Any: ...

    def move(self, move_id: int) -> Any: ...


def brain_mode() -> str:
    """``learned`` (battle brain) or ``heuristic`` (analytic campaign heuristic) from ``ARES_BATTLE_BRAIN``."""
    value = os.environ.get(ENV, "").strip().lower()
    return value if value in ("learned", "heuristic") else DEFAULT_MODE


def status_of(status1: int) -> str:
    """Gen-3 ``status1`` bit field -> brain status code."""
    value = int(status1)
    if value & 0x7:
        return "slp"
    if value & 0x80:
        return "tox"
    if value & 0x8:
        return "psn"
    if value & 0x10:
        return "brn"
    if value & 0x20:
        return "frz"
    if value & 0x40:
        return "par"
    return ""


def stages_of(raw: Sequence[int]) -> dict[str, int]:
    return {key: int(raw[index]) - 6 for index, key in enumerate(_STAGE_KEYS) if key is not None and index < len(raw)}


def _types(type1: int, type2: int) -> tuple[str, ...]:
    names = [GEN3_INDEX_TYPE.get(int(value), "???") for value in (type1, type2)]
    return tuple(dict.fromkeys(names))


def _move_view(catalog: Catalog, move_id: int, pp: int | None) -> MoveView:
    move = catalog.move(int(move_id))
    move_type = GEN3_INDEX_TYPE.get(int(move.move_type), "???")
    power = int(move.power)
    return MoveView(name=str(move.name), type=move_type, power=power, accuracy=int(move.accuracy),
                    pp=int(move.pp if pp is None else pp), category=category_for(move_type, power, 3),
                    gen3_move_id=int(move_id), max_pp=int(move.pp), priority=int(getattr(move, "priority", 0)))


def _species_name(catalog: Catalog, species: int) -> str:
    try:
        name = str(catalog.species(int(species)).name).strip()
    except Exception:  # noqa: BLE001 - a name is cosmetic
        name = ""
    return name or f"#{national_number(int(species))}"


def mon_from_battler(mon: Any, catalog: Catalog, own: bool, revealed: Sequence[int] = ()) -> MonView:
    """``BattlePokemonStruct`` -> ``MonView`` (own: full knowledge; enemy: public information only)."""
    species = int(mon.species)
    if own:
        moves = [_move_view(catalog, int(mon.moves[slot]), int(mon.pp[slot])) for slot in range(4)
                 if int(mon.moves[slot])]
        stats: dict[str, int] | None = {"atk": int(mon.attack), "def": int(mon.defense), "spa": int(mon.spAttack),
                                        "spd": int(mon.spDefense), "spe": int(mon.speed)}
    else:
        moves = [_move_view(catalog, int(move), None) for move in revealed if int(move)]
        stats = None
    return MonView(species=_species_name(catalog, species), national_dex=national_number(species),
                   level=int(mon.level), hp=int(mon.hp), max_hp=max(1, int(mon.maxHP)),
                   types=_types(int(mon.type1), int(mon.type2)), status=status_of(int(mon.status1)),
                   moves=moves, stats=stats, stages=stages_of(list(mon.statStages)))


def mon_from_party(mon: dict[str, Any], catalog: Catalog) -> MonView:
    """Decrypted party dict (``get_decrypted_player_party``) -> ``MonView``."""
    species = int(mon["species"])
    info = catalog.species(species)
    type1, type2 = (int(value) for value in info.types)
    moves = [_move_view(catalog, int(move), int(pp)) for move, pp in zip(mon["moves"], mon["pp"]) if int(move)]
    return MonView(species=_species_name(catalog, species), national_dex=national_number(species),
                   level=int(mon["level"]), hp=int(mon["hp"]), max_hp=max(1, int(mon["maxHP"])),
                   types=_types(type1, type2), status=status_of(int(mon.get("status", 0))), moves=moves,
                   stats={"atk": int(mon["attack"]), "def": int(mon["defense"]), "spa": int(mon["spAttack"]),
                          "spd": int(mon["spDefense"]), "spe": int(mon["speed"])})


@dataclass
class Turn:
    """What the bridge says about this decision point (from ``encode_battle``)."""
    active_index: int
    move_legal: tuple[bool, bool, bool, bool]
    switchable: tuple[int, ...]  # party indices the game lets us send in
    forced_switch: bool
    target_index: int = 0
    doubles: bool = False


def turn_of(features: Any, party: Sequence[dict[str, Any]]) -> Turn:
    mask = features.action_mask
    legal = tuple(bool(mask[0, slot]) for slot in range(4))
    switchable = tuple(int(index) for offset, index in enumerate(features.switch_party_indices)
                       if bool(mask[0, 4 + offset]) and int(party[int(index)]["hp"]) > 0)
    target = next((index for index in (0, 1) if bool(features.target_mask[0, index])), 0)
    return Turn(int(features.active_party_index), (legal[0], legal[1], legal[2], legal[3]), switchable,
                bool(features.forced_switch), target, bool(features.doubles))


def build_view(game: str, me: Any, enemy: Any, party: Sequence[dict[str, Any]], turn: Turn, trainer: bool,
               catalog: Catalog, revealed: Sequence[int] = (), turn_number: int = 0) -> BattleView:
    """Assemble the ``BattleView``; the active slot uses the in-battle struct (stages, current types)."""
    views = [mon_from_party(mon, catalog) for mon in party]
    me_view = mon_from_battler(me, catalog, True)
    if 0 <= turn.active_index < len(views):
        views[turn.active_index] = me_view
    legal = tuple(slot for slot in range(len(me_view.moves)) if turn.move_legal[slot])
    return BattleView(game=game, generation=3, me=me_view, enemy=mon_from_battler(enemy, catalog, False, revealed),
                      party=views, active_index=turn.active_index, is_wild=not trainer,
                      can_switch=bool(turn.switchable), can_run=False, turn=turn_number,
                      legal_moves=legal if not turn.forced_switch else ())


def decision_from_choice(choice: BrainChoice, view: BattleView, turn: Turn, proof: Any,
                         win: float | None = None) -> Any | None:
    """``BrainChoice`` -> ``core.orchestrator.BattleDecision``; ``None`` = let the heuristic decide.

    ``win`` is the strategist's win-probability estimate of the chosen option; the decision's
    ``estimated_risk`` is its complement (an estimate, never a proof).
    """
    from core.orchestrator import BattleDecision

    risk = 1.0 - max(0.0, min(1.0, float(win))) if win is not None else 0.5
    model = "battle_brain_win_probability_complement"
    reason = f"brain: {choice.reason}"[:240]
    if choice.kind == "move":
        if turn.forced_switch:
            return None
        legal = [slot for slot in range(4) if turn.move_legal[slot]]
        if legal and choice.index not in legal:
            return None
        index = choice.index if legal else 0  # no legal move: the engine plays Struggle
        return BattleDecision("move", index, 0, risk, proof, reason, turn.target_index, model, risk)
    if choice.kind == "switch":
        if choice.index not in turn.switchable or choice.index >= len(view.party):
            return None
        return BattleDecision("switch", choice.index, 0, risk, proof, reason, 0, model, risk)
    return None  # run / item: the heuristic owns escapes and the bag


@dataclass(frozen=True)
class DoublesEntry:
    """One (target, move slot) of a double battle, scored by the strategist against that target."""
    target_index: int
    slot: int
    value: float       # estimated 1v1 win probability after this move
    ko_now: float      # probability the move knocks the target out this turn
    damage: float      # expected damage, fraction of the target's current HP
    move_name: str
    reason: str = ""


def doubles_score(entry: DoublesEntry, ally_exposed: bool) -> float:
    """Doubles ranking: win estimate + a bonus for removing a foe now (fewer incoming attacks) and
    for damage; moves that also hit an exposed partner (Earthquake...) pay ``ALLY_HIT_PENALTY``."""
    penalty = ALLY_HIT_PENALTY if ally_exposed and entry.move_name.upper() in SPREAD_HITS_ALLY else 0.0
    return entry.value + 0.25 * entry.ko_now + 0.05 * min(1.0, entry.damage) - penalty


def best_doubles_entry(entries: Sequence[DoublesEntry], ally_exposed: bool) -> DoublesEntry | None:
    if not entries:
        return None
    return max(entries, key=lambda item: (doubles_score(item, ally_exposed), -item.target_index, -item.slot))


def _doubles_replacement(controller: Any, party: Sequence[dict[str, Any]], features: Any, me: Any, turn: Turn,
                         trainer: bool, proof: Any) -> Any | None:
    """Forced replacement in a double battle: the bench member with the best mean strategic matchup
    (win estimate of sending it in) over the foes still standing."""
    from core.orchestrator import BattleDecision

    candidates = [index for index in turn.switchable if 0 <= index < len(party)]
    if not candidates:
        controller.last_brain_deferral = "doubles_replacement"
        return None
    bridge, brain = controller.bridge, _base_brain(controller)
    knowledge = getattr(controller, "knowledge", None)
    totals = {index: 0.0 for index in candidates}
    foes: list[str] = []
    for battler in [int(value) for value in features.target_battlers][:2]:
        if battler < 0:
            continue
        foe = bridge.get_battle_pokemon(battler)
        if foe is None or int(foe.hp) <= 0:
            continue
        species = int(foe.species)
        revealed = list(getattr(knowledge, "revealed_moves", {}).get(species, [])) if knowledge is not None else []
        view = build_view(str(getattr(controller, "game", "emerald")), me, foe, party, replace(turn, doubles=False),
                          trainer, controller.catalog, revealed, int(getattr(controller, "_battle_turns", 0)))
        analysis = brain.analyze(view)
        foes.append(view.enemy.species)
        for index in candidates:
            option = analysis.option("switch", index)
            if option is not None:
                totals[index] += float(option.details.get("win", option.value))
    if not foes:
        controller.last_brain_deferral = "doubles_replacement"
        return None
    best = max(candidates, key=lambda index: (totals[index], -index))
    mean = totals[best] / len(foes)
    risk = 1.0 - max(0.0, min(1.0, mean))
    name = str(party[best].get("nickname") or party[best].get("species") or best)
    reason = f"brain dobles: entra {name} (victoria media {mean:.0%} contra {', '.join(foes)})"[:240]
    controller.last_battle_choice = {"kind": "switch", "index": best, "source": "learned", "doubles": True,
                                     "reason": reason, "choice": f"cambio a {name}",
                                     "scores": {str(index): round(value / len(foes), 3) for index, value in totals.items()}}
    return BattleDecision("switch", best, 0, risk, proof, reason, 0, "battle_brain_win_probability_complement", risk)


def _doubles_decision(controller: Any, party: Sequence[dict[str, Any]], features: Any, me: Any, turn: Turn,
                      trainer: bool, proof: Any) -> Any | None:
    """Per-slot move and target for a double battle; switches and replacements stay with the heuristic."""
    from core.orchestrator import BattleDecision

    if turn.forced_switch or int(me.hp) <= 0:
        return _doubles_replacement(controller, party, features, me, turn, trainer, proof)
    bridge, brain = controller.bridge, _base_brain(controller)
    battlers = [int(value) for value in features.target_battlers]
    ally_slot = battlers[2] if len(battlers) > 2 else -1
    ally = bridge.get_battle_pokemon(ally_slot) if ally_slot >= 0 else None
    ally_exposed = ally is not None and int(ally.hp) > 0 and "flying" not in _types(int(ally.type1), int(ally.type2))
    knowledge = getattr(controller, "knowledge", None)
    single = replace(turn, switchable=(), doubles=False)
    entries: list[DoublesEntry] = []
    views: dict[int, BattleView] = {}
    for target in (0, 1):
        if not bool(features.target_mask[0, target]) or battlers[target] < 0:
            continue
        foe = bridge.get_battle_pokemon(battlers[target])
        if int(foe.hp) <= 0:
            continue
        species = int(foe.species)
        revealed = list(getattr(knowledge, "revealed_moves", {}).get(species, [])) if knowledge is not None else []
        view = build_view(str(getattr(controller, "game", "emerald")), me, foe, party, replace(single, target_index=target),
                          trainer, controller.catalog, revealed, int(getattr(controller, "_battle_turns", 0)))
        brain.choose(view)
        analysis = brain.last_analysis
        if analysis is None:
            continue
        views[target] = view
        for option in analysis.options:
            if option.kind == "move" and option.usable and (option.index >= 4 or turn.move_legal[option.index]):
                name = view.me.moves[option.index].name if option.index < len(view.me.moves) else option.label
                entries.append(DoublesEntry(target, option.index, float(option.value), float(option.ko_now),
                                            float(option.damage), name, option.reason))
    best = best_doubles_entry([entry for entry in entries if entry.slot < 4], ally_exposed)
    if best is None:
        controller.last_brain_deferral = "doubles_no_move"
        return None
    score = doubles_score(best, ally_exposed)
    risk = 1.0 - max(0.0, min(1.0, best.value))
    reason = f"brain dobles: {best.move_name} -> rival {'izq' if best.target_index == 0 else 'der'}; {best.reason}"[:240]
    view = views[best.target_index]
    live = dict(brain.describe(view, BrainChoice("move", best.slot, reason)))
    live.update({"kind": "move", "index": best.slot, "source": "learned", "doubles": True,
                 "target": best.target_index, "doubles_score": round(score, 3), "reason": reason,
                 "alternatives": len(entries)})
    controller.last_battle_choice = live
    return BattleDecision("move", best.slot, 0, risk, proof, reason, best.target_index,
                          "battle_brain_win_probability_complement", risk)


REFUSAL_WINDOW = 400   # frames: re-asked this soon, same HP state, same choice = the game refused it
REFUSALS_TO_BLOCK = 2


@dataclass
class RefusalMemory:
    """Moves the game would not accept this turn (Disable, Encore, Taunt, Torment, Imprison...).

    The RAM legality mask only knows PP. When the same choice is requested again within
    ``REFUSAL_WINDOW`` frames with nothing changed (no HP moved on either side), the menu did not
    take it; after ``REFUSALS_TO_BLOCK`` such repeats the slot is blocked until the state changes,
    so the brain picks another move instead of looping until the watchdog rewinds.
    """
    state: tuple[int, ...] = ()
    frame: int = -10**9
    last: tuple[str, int] | None = None
    repeats: int = 0
    blocked: set[int] | None = None

    def observe(self, state: tuple[int, ...], frame: int) -> set[int]:
        if state != self.state:
            self.state, self.blocked, self.last, self.repeats = state, set(), None, 0
        elif frame - self.frame > REFUSAL_WINDOW:
            self.last, self.repeats = None, 0  # a normal turn went by (both missed); keep what is blocked
        self.frame = frame
        return set(self.blocked or ())

    def chose(self, kind: str, index: int) -> None:
        choice = (kind, index)
        if self.last == choice:
            self.repeats += 1
            if self.repeats >= REFUSALS_TO_BLOCK and kind == "move":
                self.blocked = (self.blocked or set()) | {index}
                self.last, self.repeats = None, 0
        else:
            self.last, self.repeats = choice, 0


def _refusals(controller: Any, me: Any, enemy: Any) -> RefusalMemory:
    memory = controller.__dict__.get("_brain_refusals")
    if not isinstance(memory, RefusalMemory):
        memory = RefusalMemory()
        controller._brain_refusals = memory
    return memory


SEARCH_ENV = "ARES_BRAIN_SEARCH"          # on/off: decision-time search on top of the brain
SEARCH_MS_ENV = "ARES_BRAIN_SEARCH_MS"    # per-decision time budget (ms)
DEFAULT_SEARCH = False                    # see artifacts/brain/report.md (search section)
DEFAULT_SEARCH_MS = 150.0


def search_enabled() -> bool:
    value = os.environ.get(SEARCH_ENV, "").strip().lower()
    if value in ("1", "on", "true", "yes"):
        return True
    if value in ("0", "off", "false", "no"):
        return False
    return DEFAULT_SEARCH


def _search_budget() -> float:
    try:
        return max(10.0, float(os.environ.get(SEARCH_MS_ENV, DEFAULT_SEARCH_MS)))
    except ValueError:
        return DEFAULT_SEARCH_MS


def _base_brain(controller: Any) -> Any:
    """The plain ``BattleBrain`` (analysis, doubles, replacements)."""
    brain = getattr(controller, "_ares_battle_brain", None)
    if brain is None:
        from .brain import BattleBrain

        brain = BattleBrain("brain")
        controller._ares_battle_brain = brain
    return brain


def _brain(controller: Any) -> Any:
    """The decision maker for singles: the brain, or the brain + search when ``ARES_BRAIN_SEARCH`` is on."""
    if not search_enabled():
        return _base_brain(controller)
    searcher = getattr(controller, "_ares_search_brain", None)
    if searcher is None:
        from .search import SearchBrain, SearchConfig

        searcher = SearchBrain(_base_brain(controller), SearchConfig(budget_ms=_search_budget()))
        controller._ares_search_brain = searcher
    return searcher


def _scripted(controller: Any) -> bool:
    try:
        from core.orchestrator import scripted_wild_battle

        return bool(scripted_wild_battle(controller.bridge))
    except (ImportError, AttributeError):
        return False


def learned_battle_decision(controller: Any, party: Sequence[dict[str, Any]], features: Any, me: Any,
                            enemy: Any) -> Any | None:
    """Brain decision for this turn of a campaign battle, or ``None`` to defer to the heuristic."""
    from core.safety.z3_integer_verifier import DamageResult

    controller.last_battle_choice = None
    controller.last_brain_deferral = ""
    turn = turn_of(features, party)
    memory = _refusals(controller, me, enemy)
    frame = int(getattr(controller.bridge, "frame_count", 0) or 0)
    blocked = memory.observe((int(me.species), int(me.hp), int(enemy.species), int(enemy.hp), int(turn.forced_switch)),
                             frame)
    if blocked:
        legal = tuple(ok and slot not in blocked for slot, ok in enumerate(turn.move_legal))
        if not any(legal) and not turn.switchable:
            controller.last_brain_deferral = "refused_moves"
            return None
        turn = replace(turn, move_legal=(legal[0], legal[1], legal[2], legal[3]))
    if controller.catalog is None:
        controller.last_brain_deferral = "no_catalog"
        return None
    _, trainer = controller.bridge.is_in_battle()
    scripted = not trainer and _scripted(controller)
    if turn.doubles:
        if not trainer and not scripted:
            controller.last_brain_deferral = "doubles_wild"
            return None
        from core.safety.z3_integer_verifier import DamageResult as _Proof

        doubles = _doubles_decision(controller, party, features, me, turn, bool(trainer),
                                    _Proof(False, 0, 0, 0, "unsupported", "battle brain: estimated win probability, no proof"))
        if doubles is not None:
            memory.chose(doubles.action, int(doubles.index))
        return doubles
    species = int(enemy.species)
    if not trainer and not turn.forced_switch:
        wanted = species in getattr(controller, "desired_species", set()) and \
            species not in getattr(controller, "owned_species", set())
        directive = getattr(controller, "_last_directive", {}) or {}
        escape = (bool(getattr(controller, "native", False)) and int(me.hp) > 0 and
                  int(getattr(controller, "_battle_escape_attempts", 0)) < 2 and directive.get("mode") in _ESCAPE_MODES)
        if scripted:
            escape = False  # story encounters re-trigger after an escape: fight them with the brain
        if wanted or escape:
            controller.last_brain_deferral = "wanted_capture" if wanted else "story_escape"
            return None
    knowledge = getattr(controller, "knowledge", None)
    revealed = list(getattr(knowledge, "revealed_moves", {}).get(species, [])) if knowledge is not None else []
    view = build_view(str(getattr(controller, "game", "emerald")), me, enemy, party, turn, bool(trainer),
                      controller.catalog, revealed, int(getattr(controller, "_battle_turns", 0)))
    brain = _brain(controller)
    choice = brain.choose(view)
    proof = DamageResult(False, 0, 0, 0, "unsupported", "battle brain: estimated win probability, no proof")
    analysis = brain.last_analysis
    option = analysis.option(choice.kind, choice.index) if analysis is not None else None
    decision = decision_from_choice(choice, view, turn, proof, option.value if option is not None else None)
    if decision is not None:
        live = dict(brain.describe(view, choice))
        live.update({"kind": choice.kind, "index": choice.index, "source": "learned"})
        controller.last_battle_choice = live
        memory.chose(decision.action, int(decision.index))
        if blocked:
            live["blocked_moves"] = sorted(blocked)
    else:
        controller.last_brain_deferral = f"choice_{choice.kind}" + ("_forced" if turn.forced_switch else "")
    return decision


__all__ = ["REFUSALS_TO_BLOCK", "REFUSAL_WINDOW", "RefusalMemory", "ALLY_HIT_PENALTY", "DEFAULT_MODE", "DoublesEntry", "ENV", "SPREAD_HITS_ALLY", "Turn",
           "best_doubles_entry", "doubles_score", "brain_mode", "build_view", "decision_from_choice",
           "learned_battle_decision", "mon_from_battler", "mon_from_party", "stages_of", "status_of", "turn_of"]
