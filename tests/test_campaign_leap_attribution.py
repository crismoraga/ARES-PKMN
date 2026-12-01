"""A whiteout belongs to the trainer that won it (FireRed Silph Co. 7F rival vs SILPH_GIOVANNI).

The orchestrator booked every defeat on the first unfinished objective, so two losses to the
Silph Co. 7F rival (Pidgeot/Alakazam/Charizard, TRAINER_RIVAL_SILPH_*) raised SILPH_GIOVANNI's
retry level to 52 and imposed the lone-lead support rule. The fight is identified by
gTrainerBattleOpponent_A, compared with the trainers the objective's own script battles.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from core.navigation.script_gates import script_trainers
from core.navigation.source_data import load_map_catalog
from core.orchestrator import AresAutonomousOrchestrator
from core.planner.htn_planner import HTNCampaignPlanner
from core.planner.readiness import CampaignPreparationPolicy, attribute_defeat
from core.strategy_knowledge import OpponentMemory

CONSTANTS = load_map_catalog("firered").constants
GIOVANNI = CONSTANTS["TRAINER_BOSS_GIOVANNI_2"]
RIVAL = CONSTANTS["TRAINER_RIVAL_SILPH_SQUIRTLE"]
OBJECTIVE = "SILPH_GIOVANNI"
SILPH_7F, SILPH_11F = (list(load_map_catalog("firered").by_name[name]) for name in ("SilphCo_7F", "SilphCo_11F"))
RIVAL_ROSTER = {18: 50, 65: 49, 6: 50}  # Pidgeot, Alakazam, Charizard


def test_script_trainers_resolve_the_objective_and_the_rival() -> None:
    assert script_trainers("firered", "SilphCo_11F_EventScript_GiovanniTriggerLeft") == {"TRAINER_BOSS_GIOVANNI_2"}
    rival = script_trainers("firered", "SilphCo_7F_EventScript_RivalTriggerTop")
    assert {"TRAINER_RIVAL_SILPH_SQUIRTLE", "TRAINER_RIVAL_SILPH_BULBASAUR", "TRAINER_RIVAL_SILPH_CHARMANDER"} <= rival
    assert "TRAINER_BOSS_GIOVANNI_2" not in rival


def test_attribution_rules() -> None:
    ids = frozenset({GIOVANNI})
    assert attribute_defeat(True, GIOVANNI, ids) == "objective"
    assert attribute_defeat(True, RIVAL, ids) == "other"
    assert attribute_defeat(False, RIVAL, ids) == "unknown"      # wild battle: legacy handling
    assert attribute_defeat(True, None, ids) == "unknown"         # id not read
    assert attribute_defeat(True, RIVAL, frozenset()) == "unknown"  # objective is not a trainer fight


def _whiteout(fought: int, battle_map: list[int]) -> Any:
    planner = HTNCampaignPlanner()
    order = [task.milestone_id for task in planner.campaign_dag]
    completed = set(order[:order.index(OBJECTIVE)])
    events: list[dict[str, Any]] = []
    me: Any = SimpleNamespace(
        game="firered", planner=planner, opponents=OpponentMemory(), _objective_trainer_ids={},
        metrics=SimpleNamespace(completed_milestones=completed), _lessons_dirty=False, _directive_signature=("x",),
        bridge=SimpleNamespace(get_decrypted_player_party=lambda: [{"level": 50}, {"level": 10}]),
        _battle_start={"trainer": True, "trainer_id": fought, "map": battle_map, "prepared": True},
        _last_trainer_roster=(dict(RIVAL_ROSTER), {}), counter_plans=[], events=events,
        _record=lambda kind, **data: events.append({"kind": kind, **data}), _save_lessons=lambda force=False: None)
    me._update_counter_plan = lambda objective: me.counter_plans.append(objective)
    me._trainer_ids = lambda task: AresAutonomousOrchestrator._trainer_ids(me, task)
    me._trainer_name = lambda trainer_id: AresAutonomousOrchestrator._trainer_name(me, trainer_id)
    AresAutonomousOrchestrator._record_defeat(me)
    return me


def test_rival_defeat_in_silph_does_not_inflate_giovanni() -> None:
    me = _whiteout(RIVAL, SILPH_7F)
    records = me.planner.preparation.records
    assert OBJECTIVE not in records                         # retry level, defeats untouched
    assert records["TRAINER_RIVAL_SILPH_SQUIRTLE"].defeats == 1  # booked on the rival itself
    assert OBJECTIVE not in me.opponents.rosters and not me.counter_plans  # no roster of the wrong trainer
    event = me.events[-1]
    assert event["attribution"] == "other" and event["current_objective"] == OBJECTIVE
    assert event["objective"] == "TRAINER_RIVAL_SILPH_SQUIRTLE"


def test_giovannis_own_defeat_still_counts_and_learns_the_roster() -> None:
    me = _whiteout(GIOVANNI, SILPH_11F)
    record = me.planner.preparation.records[OBJECTIVE]
    assert record.defeats == 1 and record.retry_level == 52
    assert me.opponents.rosters[OBJECTIVE] == RIVAL_ROSTER and me.counter_plans == [OBJECTIVE]


def test_defeat_by_another_campaign_trainer_is_booked_on_that_milestone() -> None:
    me = _whiteout(CONSTANTS["TRAINER_LEADER_KOGA"], SILPH_7F)
    assert OBJECTIVE not in me.planner.preparation.records
    assert me.planner.preparation.records["GYM_5_KOGA"].defeats == 1


def test_unknown_trainer_id_keeps_the_legacy_map_rule() -> None:
    me = _whiteout(0, SILPH_7F)
    assert me.planner.preparation.records[OBJECTIVE].defeats == 1 and OBJECTIVE not in me.opponents.rosters
    assert me.events[-1]["attribution"] == "unknown"


def test_policy_after_a_rival_loss_keeps_giovannis_level_target() -> None:
    policy = CampaignPreparationPolicy()
    policy.record_defeat("TRAINER_RIVAL_SILPH_SQUIRTLE", 50, prepared=True)
    party = [{"species": 3, "level": 44, "hp": 150, "maxHP": 150, "moves": [75], "pp": [20]}]
    readiness = policy.assess(OBJECTIVE, 45, party, [], lambda move: (0, 55))
    assert readiness.ready and readiness.target_level == 39  # ceil(45 * 0.85), no defeat-driven retry level
