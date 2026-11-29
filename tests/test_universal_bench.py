"""Transfer benchmark: report aggregation (synthetic run dirs), command grid, and the --no-textbook plumbing."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from ares_u.universal.agent import UniversalAgent
from ares_u.universal.knowledge import KnowledgeBase
from ares_u.universal.model import BattleInfo, MonInfo, MoveInfo, ScreenInfo, Snapshot
from scripts import ares_u_bench as bench
from scripts import ares_u_universal as universal


# ---------------------------------------------------------------------------------------------- synthetic runs
def write_run(runs: Path, tag: str, cond: str, seed: int, milestones: dict[str, int], frames: int = 400_000,
              stats: dict[str, int] | None = None, firsts: dict[str, int] | None = None) -> None:
    run_id = f"bench-{tag}-cristal-{cond}-s{seed}"
    (runs / run_id).mkdir(parents=True)
    report = {"run_id": run_id, "game": "cristal", "frames": frames, "wall_s": 100.0,
              "milestones": {n: {"frame": f} for n, f in milestones.items()}, "firsts": firsts or {},
              "stats": {"wins": 10, "losses": 0, "attack_turns": 20, "se_available": 10, "se_chosen": 5, "nve_chosen": 2,
                        "immune_chosen": 0, "faints": 1, "battles": 10, **(stats or {})},
              "use_textbook": False, "use_brain": False}
    (runs / run_id / "report.json").write_text(json.dumps(report), encoding="utf-8")


@pytest.fixture()
def runs(tmp_path: Path) -> Path:
    path = tmp_path / "runs"
    path.mkdir()
    # baseline: slow, reaches cherrygrove in 2 of 5 runs; transfer: fast and always reaches it
    for seed, (start, town) in enumerate([(10_000, None), (11_000, 300_000), (12_000, None), (13_000, 350_000),
                                          (14_000, None)]):
        ms = {"starter": start, **({"cherrygrove": town} if town else {})}
        write_run(path, "t", "notextbook-empty", seed, ms, stats={"se_chosen": 3 + seed % 2, "nve_chosen": 8 + seed})
    for seed in range(5):
        write_run(path, "t", "notextbook-transfer", seed,
                  {"starter": 9_000 + 100 * seed, "cherrygrove": 100_000 + 1_000 * seed},
                  firsts={"heal": 50_000 + seed}, stats={"se_chosen": 9, "nve_chosen": seed % 2})
    write_run(path, "other", "empty", 0, {"starter": 1})           # other tag: ignored
    (path / "bench-t-cristal-empty-s9").mkdir()                    # no report.json: ignored
    return path


def test_collect_runs_filters_by_tag_and_needs_a_report(runs: Path) -> None:
    found = bench.collect_runs(runs, "t")
    assert len(found) == 10
    assert {r.cond for r in found} == {"notextbook-empty", "notextbook-transfer"}
    assert sorted(r.seed for r in found if r.cond == "notextbook-empty") == [0, 1, 2, 3, 4]
    assert bench.collect_runs(runs, "t", "rojo") == []
    run = next(r for r in found if r.cond == "notextbook-transfer" and r.seed == 0)
    assert run.milestones["first_heal"] == 50_000        # report 'firsts' become a milestone


def test_tag_with_dashes_is_matched_literally(tmp_path: Path) -> None:
    write_run(tmp_path, "a-b", "empty", 1, {"starter": 5})
    write_run(tmp_path, "a", "empty", 1, {"starter": 7})
    assert [r.milestones["starter"] for r in bench.collect_runs(tmp_path, "a-b")] == [5]
    assert [r.milestones["starter"] for r in bench.collect_runs(tmp_path, "a")] == [7]


def test_quantile_and_censoring() -> None:
    assert bench.quantile([1.0, 2.0, 3.0, 4.0, 5.0], 0.5) == 3.0
    assert bench.quantile([1.0, 2.0, math.inf, math.inf, math.inf], 0.5) == math.inf   # more than half censored
    assert bench.quantile([1.0, 2.0, 3.0, 4.0], 0.25) == 1.75
    assert bench.fmt_frames(math.inf, 400_000) == ">400,000"


def test_report_milestones_reach_rate_median_iqr(runs: Path) -> None:
    report = bench.build_report(bench.collect_runs(runs, "t"), "t", "cristal", 400_000)
    empty = report["conditions"]["notextbook-empty"]["milestones"]
    transfer = report["conditions"]["notextbook-transfer"]["milestones"]
    assert (empty["starter"]["reached"], empty["starter"]["n"]) == (5, 5)
    assert empty["starter"]["median"] == 12_000 and empty["starter"]["q1"] == 11_000 and empty["starter"]["q3"] == 13_000
    assert (empty["cherrygrove"]["reached"], empty["cherrygrove"]["n"]) == (2, 5)
    assert math.isinf(empty["cherrygrove"]["median"])                 # censored: fewer than half reached it
    assert transfer["cherrygrove"]["reached"] == 5 and transfer["cherrygrove"]["median"] == 102_000
    assert transfer["first_heal"]["reached"] == 5 and empty["first_heal"]["reached"] == 0
    assert report["milestone_order"][0] == "starter"


def test_report_battle_metrics_and_pair_statistics(runs: Path) -> None:
    report = bench.build_report(bench.collect_runs(runs, "t"), "t", "cristal", 400_000)
    metrics = report["conditions"]["notextbook-transfer"]["metrics"]
    assert metrics["se_chosen_given_available"]["median"] == pytest.approx(0.9)        # 9 / 10
    assert metrics["nve_immune_frac"]["median"] == 0.0 and metrics["nve_immune_frac"]["q3"] == pytest.approx(0.05)
    assert metrics["win_rate"]["median"] == 1.0
    pair = report["pairs"]["notextbook-transfer vs notextbook-empty"]
    cmp = pair["comparison"]
    assert cmp["milestones"]["cherrygrove"]["p"] < 0.05                 # 5 reached vs 2 reached of 5, censored
    assert cmp["milestones"]["cherrygrove"]["diff_median"] < 0           # the transfer group is faster
    assert cmp["metrics"]["se_chosen_given_available"]["diff_median"] > 0
    assert cmp["metrics"]["se_chosen_given_available"]["ci_lo"] <= cmp["metrics"]["se_chosen_given_available"]["diff_median"] <= \
        cmp["metrics"]["se_chosen_given_available"]["ci_hi"]
    assert pair["decision"]["primary_milestone"] == "cherrygrove"
    assert pair["decision"]["outcome"] == "helped"
    assert "AYUDO" in pair["verdict"]


def test_identical_groups_give_no_effect_verdict(tmp_path: Path) -> None:
    for seed in range(5):
        for cond in ("empty", "transfer"):
            write_run(tmp_path, "n", cond, seed, {"starter": 10_000 + 10 * seed, "cherrygrove": 100_000 + seed})
    report = bench.build_report(bench.collect_runs(tmp_path, "n"), "n", "cristal", 400_000)
    pair = report["pairs"]["transfer vs empty"]
    assert pair["decision"]["outcome"] == "no_effect"
    assert "NO se detecta" in pair["verdict"]


def test_holm_and_mann_whitney() -> None:
    adjusted = bench.holm({"a": 0.01, "b": 0.02, "c": 0.5, "d": math.nan})
    assert adjusted["a"] == pytest.approx(0.03) and adjusted["b"] == pytest.approx(0.04) and adjusted["c"] == 0.5
    assert math.isnan(adjusted["d"])
    clear = bench.mann_whitney([1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 11.0, 12.0, 13.0, 14.0])
    assert clear["p"] < 0.02 and clear["effect"] == pytest.approx(1.0)
    assert math.isnan(bench.mann_whitney([1.0], [2.0, 3.0])["p"])


def test_report_cli_writes_md_and_json(runs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out"
    assert bench.main(["report", "--tag", "t", "--game", "cristal", "--runs-dir", str(runs), "--out-dir", str(out),
                       "--frames", "400000", "--source-kb", str(tmp_path / "nokb.json")]) == 0
    md = (out / "t.md").read_text(encoding="utf-8")
    data = json.loads((out / "t.json").read_text(encoding="utf-8"))
    assert "Veredicto" in md and "cherrygrove" in md
    assert data["conditions"]["notextbook-empty"]["milestones"]["cherrygrove"]["median"] == ">censored"
    assert data["tag"] == "t"


def test_kb_info_counts_non_neutral_type_evidence(tmp_path: Path) -> None:
    kb = KnowledgeBase.empty(tmp_path / "kb.json")
    kb.observe_effectiveness("water", ("fire",), 2.0, 1)
    kb.observe_effectiveness("normal", ("normal",), 1.0, 1)
    kb.save()
    info = bench.kb_info_of(tmp_path / "kb.json")
    assert info is not None and info["types"] == 2 and info["types_non_neutral"] == 1
    assert bench.kb_info_of(tmp_path / "missing.json") is None


# ---------------------------------------------------------------------------------------------- command grid
def test_command_grid_flags_ids_and_private_kb_copy(tmp_path: Path) -> None:
    source = tmp_path / "src.json"
    jobs = bench.plan_jobs("tg", "cristal", ["notextbook-empty", "notextbook-transfer", "transfer", "nobrain-empty"], [1, 2],
                           400_000, source, tmp_path / "runs", python="py")
    assert [j.run_id for j in jobs[:4]] == ["bench-tg-cristal-notextbook-empty-s1", "bench-tg-cristal-notextbook-transfer-s1",
                                            "bench-tg-cristal-transfer-s1", "bench-tg-cristal-nobrain-empty-s1"]
    by_cond = {j.cond: j for j in jobs if j.seed == 1}
    for job in jobs:
        for flag in ("--no-publish", "--fresh-memory"):
            assert flag in job.cmd
        assert job.cmd[job.cmd.index("--kb-save") + 1] == "never"
        assert job.cmd[job.cmd.index("--frames") + 1] == "400000"
        assert job.cmd[job.cmd.index("--run-id") + 1] == job.run_id
        assert job.cmd[job.cmd.index("--kb") + 1] == str(tmp_path / "runs" / job.run_id / "kb_in.json")  # never the source
    assert "--no-textbook" in by_cond["notextbook-empty"].cmd and "--kb-empty" in by_cond["notextbook-empty"].cmd
    assert by_cond["notextbook-empty"].kb_copy is None
    assert "--no-textbook" in by_cond["notextbook-transfer"].cmd and "--kb-empty" not in by_cond["notextbook-transfer"].cmd
    assert by_cond["notextbook-transfer"].kb_copy == tmp_path / "runs" / "bench-tg-cristal-notextbook-transfer-s1" / "kb_in.json"
    assert "--no-textbook" not in by_cond["transfer"].cmd and "--no-brain" not in by_cond["transfer"].cmd
    assert "--no-brain" in by_cond["nobrain-empty"].cmd and "--no-textbook" not in by_cond["nobrain-empty"].cmd
    with pytest.raises(SystemExit):
        bench.parse_condition("bogus-transfer")


# ---------------------------------------------------------------------------------------------- --no-textbook plumbing
def test_effectiveness_without_textbook_only_uses_measurements(tmp_path: Path) -> None:
    kb = KnowledgeBase.empty(tmp_path / "kb.json")
    assert kb.effectiveness("fire", ("grass",), 2)[0] == 2.0                       # textbook prior
    assert kb.effectiveness("fire", ("grass",), 2, use_textbook=False) == (1.0, 0.0)   # nothing measured: neutral, no weight
    kb.observe_effectiveness("fire", ("grass",), 0.5, 2, weight=2.0)
    assert kb.effectiveness("fire", ("grass",), 2, use_textbook=False) == (0.5, 2.0)


def move(name: str, kind: str, power: int, pp: int = 10) -> MoveInfo:
    return MoveInfo(1, name, kind, power, 100, pp, 20)


EMBER_MON = MonInfo(155, 155, "CYNDAQUIL", 10, 30, 30, ("fire",), "", (move("PLACAJE", "normal", 40), move("ASCUAS", "fire", 20)))
GRASS_FOE = MonInfo(1, 1, "BULBASAUR", 8, 25, 25, ("grass",), "", ())


class FakeAdapter:
    key = "cristal"
    generation = 2
    frame_count = 0
    settle_waits = 0
    settle_timeouts = 0


def battle_snapshot(enemy: MonInfo = GRASS_FOE, me: MonInfo = EMBER_MON) -> Snapshot:
    screen = ScreenInfo(lines=(), textbox=False, prompt=False, menu=None)
    return Snapshot(frame=0, map=(10, 1), x=1, y=1, facing="down", mode="battle", screen=screen, party=(me,),
                    battle=BattleInfo(kind="wild", me=me, enemy=enemy, active_index=0), badges=0, money=0, bag=(),
                    event_flags=0, dex_owned=1)


def make_agent(tmp_path: Path, use_textbook: bool, kb: KnowledgeBase | None = None) -> UniversalAgent:
    kb = kb or KnowledgeBase.empty(tmp_path / "kb.json")
    return UniversalAgent(FakeAdapter(), kb, run_id="t", run_dir=tmp_path / "run", publish=False,  # type: ignore[arg-type]
                          use_brain=False, use_textbook=use_textbook)


def test_agent_policy_uses_textbook_only_when_allowed(tmp_path: Path) -> None:
    snap = battle_snapshot()
    with_book = make_agent(tmp_path / "a", True)
    without = make_agent(tmp_path / "b", False)
    assert with_book.choose(snap).index == 1        # Ember: the chart says fire > grass
    assert without.choose(snap).index == 0          # nothing measured yet: the stronger Tackle
    learned = KnowledgeBase.empty(tmp_path / "kb2.json")
    learned.observe_effectiveness("fire", ("grass",), 2.0, 2, weight=3.0)
    assert make_agent(tmp_path / "c", False, learned).choose(snap).index == 1   # ...but a measured 2x is used
    assert without.use_textbook is False and with_book.report()["use_textbook"] is True


def test_attack_quality_counters_judge_with_the_game_chart(tmp_path: Path) -> None:
    agent = make_agent(tmp_path, False)
    me = EMBER_MON
    agent.count_attack_quality(me.moves, me.moves[0], GRASS_FOE)   # Tackle (neutral) while Ember is super effective
    agent.count_attack_quality(me.moves, me.moves[1], GRASS_FOE)   # Ember: super effective chosen
    water_foe = MonInfo(7, 7, "SQUIRTLE", 8, 25, 25, ("water",), "", ())
    agent.count_attack_quality(me.moves, me.moves[1], water_foe)   # Ember vs water: not very effective, SE unavailable
    ghost_foe = MonInfo(92, 92, "GASTLY", 8, 25, 25, ("ghost",), "", ())
    agent.count_attack_quality(me.moves, me.moves[0], ghost_foe)   # Tackle vs ghost: immune (gen 2)
    status = move("RUGIDO", "normal", 0)
    agent.count_attack_quality((status,), status, GRASS_FOE)       # not an attack: ignored
    st = agent.stats
    assert (st["attack_turns"], st["se_available"], st["se_chosen"], st["nve_chosen"], st["immune_chosen"]) == (4, 2, 1, 1, 1)


class StubAdapter:
    key = "cristal"
    generation = 2

    def load_state(self, data: bytes) -> None:
        pass

    def wait(self, frames: int) -> None:
        pass

    def close(self) -> None:
        pass


@pytest.mark.parametrize(("flags", "textbook", "brain"), [([], True, True), (["--no-brain"], True, False),
                                                           (["--no-textbook"], False, False)])
def test_runner_passes_no_textbook_to_the_agent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flags: list[str],
                                                textbook: bool, brain: bool) -> None:
    seen: dict[str, Any] = {}

    class StubAgent:
        def __init__(self, adapter: Any, kb: Any, **kwargs: Any) -> None:
            seen.update(kwargs)
            seen["kb"] = kb

        def run(self, max_frames: int, max_seconds: float = 0.0) -> dict[str, Any]:
            return {"frames": 0, "milestones": {}, "stats": {}, "maps_visited": 0}

    monkeypatch.setattr(universal, "UniversalAgent", StubAgent)
    monkeypatch.setattr(universal, "make_adapter", lambda key: StubAdapter())
    monkeypatch.setattr(universal, "UNIVERSAL", tmp_path)
    start = tmp_path / "start.state"
    start.write_bytes(b"x")
    kb_in = tmp_path / "kb_in.json"
    assert universal.main(["run", "--game", "cristal", "--run-id", "x", "--no-publish", "--kb-save", "never", "--kb-empty",
                           "--kb", str(kb_in), "--start", str(start), "--frames", "10", *flags]) == 0
    assert seen["use_textbook"] is textbook and seen["use_brain"] is brain
    assert seen["kb_save"] == "never" and seen["kb"].path == kb_in and not kb_in.exists()


def test_exploratory_findings_and_dependent_seeds_are_flagged(tmp_path: Path) -> None:
    for seed in range(5):   # same deep milestone, but the opening is faster with transfer
        write_run(tmp_path, "x", "empty", seed, {"starter": 20_000 + 10 * min(seed, 3), "cherrygrove": 100_000 + seed})
        write_run(tmp_path, "x", "transfer", seed, {"starter": 10_000 + 10 * seed, "cherrygrove": 100_000 + seed})
    report = bench.build_report(bench.collect_runs(tmp_path, "x"), "x", "cristal", 400_000)
    pair = report["pairs"]["transfer vs empty"]
    assert pair["decision"]["outcome"] == "no_effect"                       # primary outcome: deepest milestone, unchanged
    assert pair["decision"]["secondary_p05"] == {"frames hasta starter": "better"}
    assert "exploratorios" in pair["verdict"] and "a favor de la transferencia" in pair["verdict"]
    assert report["conditions"]["empty"]["distinct_early_trajectories"] == 5   # cherrygrove differs by seed: all distinct
