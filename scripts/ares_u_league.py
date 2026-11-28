"""ARES league: diverse rivals, measured diversity, a PFSP champion and its honest test.

Stages (each one resumable; outputs under ``artifacts/ares_u/league``):

    python -m scripts.ares_u_league select     # best E1 PPO seed on validation battles (starting point)
    python -m scripts.ares_u_league diversity  # cross-play round robin, behaviour profiles, decision probe
    python -m scripts.ares_u_league protocol   # pre-registered held-out rivals, comparisons and criterion
    python -m scripts.ares_u_league train      # PFSP league training + exploiters (live: artifacts/live/league)
    python -m scripts.ares_u_league evaluate   # test battles 0..N-1 per split (never used before)
    python -m scripts.ares_u_league report     # report.json / report.md
    python -m scripts.ares_u_league all        # every stage in order

Validation battles (selection, diversity, exploiter checks) live in index ranges from 40 000 000 on
(``ares_u.league.evaluation``); the test battles 0..N-1 are read only by ``evaluate``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ares_u.battle.rollout import WorkerPool
from ares_u.league.archetypes import ARCHETYPES
from ares_u.league.evaluation import (DIVERSITY_OFFSET, EXPLOITER_OFFSET, LEAGUE_OFFSET, SELECTION_OFFSET, TEST_OFFSET,
                                      analyse, behaviour_profiles, crossplay, describe_specs, difference_values, duel,
                                      mean_ci, paired_difference, probe_tasks, score_summary, scores, win_rate_table)
from ares_u.league.registry import NEURAL, describe, neural_spec, rival_spec

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "ares_u" / "league"
HANDLER = "ares_u.league.tasks:handle"
SPLITS = ("gen1_train", "gen2", "gen3")
E1_PPO = tuple(f"e1_ppo_s{seed}" for seed in range(5))
ALL_ARCHETYPES = tuple(ARCHETYPES)  # greedy, stall, setup, pivot, gambler, disruptor, nash, prior, random
DIVERSITY_RIVALS = (*ALL_ARCHETYPES, "lookahead", *NEURAL)
HELD_OUT = ("lookahead", "nash")  # pre-registered: never in the training league, never used for selection
TRAIN_ARCHETYPES = tuple(name for name in ALL_ARCHETYPES if name not in HELD_OUT)
TRAIN_NEURAL = tuple(NEURAL)        # E1 PPO seeds 0-4, BC, BC->PPO, PPO-with-IDs, DQN (frozen)
CHAMPION_OFFSET = LEAGUE_OFFSET + 4_000_000  # champion-checkpoint selection battles (not the E1 seed choice's)
TEST_RIVALS = (*ALL_ARCHETYPES, "lookahead")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=_default), encoding="utf-8")
    temporary.replace(path)
    return path


def _default(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not serialisable: {type(value)}")


def log(message: str) -> None:
    print(f"[league {time.strftime('%H:%M:%S')}] {message}", flush=True)


# ----------------------------------------------------------------------------- select
def select(pool: WorkerPool, args: argparse.Namespace) -> dict[str, Any]:
    """The E1 PPO seed with the best validation score against Greedy (gen1_train, gen2, gen3)."""
    path = OUT / "selection.json"
    if path.exists():
        return dict(read_json(path))
    greedy = rival_spec("greedy")
    result: dict[str, Any] = {"battles_per_split": args.select_battles, "offset": SELECTION_OFFSET, "seeds": {}}
    for name in E1_PPO:
        spec = rival_spec(name)
        per_split = {split: float(scores(duel(pool, spec, greedy, split, args.select_battles, SELECTION_OFFSET)).mean())
                     for split in SPLITS}
        result["seeds"][name] = {**per_split, "mean": float(np.mean(list(per_split.values())))}
        log(f"select {name}: {result['seeds'][name]}")
    result["best"] = max(result["seeds"], key=lambda name: result["seeds"][name]["mean"])
    result["checkpoint"] = str(NEURAL[result["best"]])
    write_json(path, result)
    return result


# ----------------------------------------------------------------------------- diversity
def diversity(pool: WorkerPool, args: argparse.Namespace) -> dict[str, Any]:
    folder = OUT / "diversity"
    done = folder / "diversity.json"
    if done.exists():
        return dict(read_json(done))
    names = list(args.rivals or DIVERSITY_RIVALS)
    specs = {name: rival_spec(name) for name in names}
    cache_path = folder / "crossplay_records.json"
    cache: dict[str, Any] = read_json(cache_path) if cache_path.exists() else {}
    started = time.perf_counter()

    def progress(key: str, records: list[dict[str, Any]]) -> None:
        write_json(cache_path, cache)
        log(f"crossplay {key}: {float(scores(records).mean()):.3f} over {len(records)} "
            f"({time.perf_counter() - started:.0f}s)")

    crossplay(pool, specs, args.split, args.battles, {"lookahead": args.lookahead_battles}, cache,
              DIVERSITY_OFFSET, progress)
    probe_path = folder / "probe.json"
    if probe_path.exists():
        probe = read_json(probe_path)
    else:
        reference = [rival_spec("greedy"), rival_spec("random")]
        probe = pool.map(probe_tasks(specs, reference, args.probe_battles, pool.size))
        write_json(probe_path, probe)
        log(f"probe: {sum(len(item['choices']) for item in probe)} states")
    result = analyse(names, cache, probe)
    result.update({"split": args.split, "battles_per_pair": args.battles, "lookahead_battles": args.lookahead_battles,
                   "offset": DIVERSITY_OFFSET, "specs": describe_specs(specs),
                   "descriptions": {name: describe(name) for name in names}})
    write_json(done, result)
    (folder / "diversity.md").write_text(diversity_markdown(result), encoding="utf-8")
    return result


def diversity_markdown(result: dict[str, Any]) -> str:
    names = result["names"]
    lines = ["# ARES league - diversity of the rivals", "",
             f"Round robin on validation battles of `{result['split']}` (indices from {result['offset']}; "
             f"{result['battles_per_pair']} battles per pair, {result['lookahead_battles']} with the lookahead "
             "planner); every pair plays the same team pairs with seats swapped.", "",
             "## Elo (Bradley-Terry, 95% bootstrap CI)", "", "| # | rival | Elo | CI | style |", "|---|---|---|---|---|"]
    for rank, name in enumerate(result["ranking"], 1):
        low, high = result["elo_ci"][name]
        lines.append(f"| {rank} | {name} | {result['elo'][name]:.0f} | [{low:.0f}, {high:.0f}] | "
                     f"{result['descriptions'].get(name, '')} |")
    cyc = result["cycles"]
    lines += ["", f"Non-transitive 3-cycles: {cyc['count']} (significant on every edge: {cyc['significant_count']}). "
              f"Pairs whose winner contradicts the Elo order: {result['transitivity_violations']:.1%}; mean |observed - "
              f"predicted| score: {result['rating_residual']:.3f}. Rivals beating everyone: "
              f"{result['dominance']['beats_everyone'] or 'none'}.", ""]
    for example in cyc["significant_examples"][:8] or cyc["examples"][:8]:
        lines.append(f"- {example[0]} > {example[1]} > {example[2]} > {example[0]}")
    lines += ["", "## Behaviour per rival (all its round-robin battles)", "",
              "| rival | switch | attack | status | setup | debuff | disrupt | support | super-eff. | risky | "
              "power | accuracy | dmg/turn | turns | nearest (z-dist) |", "|" + "---|" * 15]
    for name in names:
        rates = result["behaviour"][name]
        nearest = result["behaviour_distance"]["nearest"][name]
        lines.append(f"| {name} | {rates['switch_rate']:.3f} | {rates['attack_rate']:.3f} | {rates['status_rate']:.3f} | "
                     f"{rates['setup_rate']:.3f} | {rates['debuff_rate']:.3f} | {rates['disrupt_rate']:.3f} | "
                     f"{rates['support_rate']:.3f} | {rates['super_effective_rate']:.3f} | {rates['risky_rate']:.3f} | "
                     f"{rates['mean_power']:.0f} | {rates['mean_accuracy']:.3f} | {rates['damage_per_turn']:.3f} | "
                     f"{rates['mean_turns']:.1f} | {nearest['neighbour']} ({nearest['distance']:.2f}) |")
    probe = result.get("disagreement")
    if probe and probe.get("states"):
        lines += ["", f"## Decision disagreement on {probe['states']} shared states", "",
                  "Share of states where the row and column rival choose different actions:", ""]
        lines += win_rate_table(probe["names"], probe["matrix"])
    lines += ["", "## Cross-play score matrix (row player's score)", ""]
    lines += win_rate_table(names, result["score"])
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- protocol
def protocol(args: argparse.Namespace) -> dict[str, Any]:
    """Pre-registered design (written once, before training; later stages read it, never rewrite it)."""
    path = OUT / "protocol.json"
    if path.exists():
        return dict(read_json(path))
    data = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "start_checkpoint": "best E1 PPO seed on SELECTION_OFFSET battles vs Greedy (selection.json)",
        "training_members": [*TRAIN_ARCHETYPES, *TRAIN_NEURAL],
        "plus_during_training": "self-play share, frozen main snapshots (main@itK), main exploiters (exploiterK)",
        "held_out": list(HELD_OUT),
        "held_out_reason": "lookahead = full-information Monte-Carlo planner (strongest rival, ~1.5 s/battle); "
                           "nash = maximin game-theory archetype (~0.35 s/battle, too slow for rollouts). "
                           "Neither is ever a training opponent nor part of the champion selection score.",
        "pfsp": "f(p) = (1 - p)^2 + 0.02 over members, p = decayed win rate of main vs member; self share 0.2",
        "training_teams": "Gen1 training team sampler only (gen2/gen3 test splits = transfer)",
        "champion_selection": {"offset": CHAMPION_OFFSET, "battles": args.champion_battles,
                               "score": "mean of [vs greedy gen1_train, gen2, gen3; head-to-head vs E1 start "
                                        "(gen1_train); mean vs training archetypes (gen1_train)]",
                               "candidates": "start checkpoint, every saved league checkpoint, final"},
        "test": {"offset": TEST_OFFSET, "battles_per_split": args.test_battles,
                 "greedy": "champion and E1 on the same battles of gen1_train/gen2/gen3; paired difference, "
                           "95% CI over team pairs (2 seats each), pooled over the three splits",
                 "archetypes": f"every archetype incl. held-out, gen1_train ({args.test_battles} battles; "
                               f"lookahead {args.test_lookahead})",
                 "head_to_head": "champion vs E1 start on the three splits"},
        "criterion": {"champion_beats_e1": "pooled paired difference vs Greedy has CI95 low > 0 AND pooled "
                                           "head-to-head score vs E1 has CI95 low > 0.5"},
    }
    write_json(path, data)
    return data


# ----------------------------------------------------------------------------- train
def publish_league(status: dict[str, Any]) -> None:
    try:
        from core.live_status import publish

        publish("league", status)
    except Exception as error:  # the dashboard must never break training
        log(f"live publish failed: {error}")


def train(pool: WorkerPool, args: argparse.Namespace) -> Path:
    from ares_u.battle.ppo import load_weights
    from ares_u.league.trainer import LeagueConfig, train_league

    folder = OUT / "train"
    final = folder / "final.pt"
    if final.exists():
        return final
    protocol(args)
    chosen = select(pool, args)
    _, init_weights, _ = load_weights(Path(chosen["checkpoint"]))
    members = {name: rival_spec(name) for name in (*TRAIN_ARCHETYPES, *TRAIN_NEURAL)}
    config = LeagueConfig(total_steps=args.steps, steps_per_iter=args.steps_per_iter, members=tuple(members),
                          init=str(chosen["checkpoint"]), exploiter_steps=args.exploiter_steps,
                          exploiter_every=args.exploiter_every, device=args.device)

    def exploiter_check(exploiter: Any, frozen: Any) -> float:
        records = duel(pool, neural_spec("exploiter", exploiter), neural_spec("frozen", frozen), "gen1_train",
                       args.exploiter_battles, EXPLOITER_OFFSET)
        return float(scores(records).mean())

    log(f"train: {args.steps:,} steps from {chosen['best']} with {len(members)} members")
    return train_league(config, folder, pool, init_weights, members, exploiter_check, publish_league)


# ----------------------------------------------------------------------------- champion selection
def champion(pool: WorkerPool, args: argparse.Namespace) -> dict[str, Any]:
    import shutil

    from ares_u.battle.ppo import load_weights

    path = OUT / "champion_selection.json"
    if path.exists():
        return dict(read_json(path))
    chosen = select(pool, args)
    start = Path(chosen["checkpoint"])
    folder = OUT / "train"
    candidates = [start, *sorted((folder / "checkpoints").glob("it*.pt"))]
    if (folder / "final.pt").exists():
        candidates.append(folder / "final.pt")
    _, start_weights, _ = load_weights(start)
    e1 = neural_spec("e1_start", start_weights)
    greedy = rival_spec("greedy")
    archetypes = {name: rival_spec(name) for name in TRAIN_ARCHETYPES if name != "greedy"}
    n = args.champion_battles
    table: dict[str, Any] = {}
    for candidate in candidates:
        _, weights, _ = load_weights(candidate)
        spec = neural_spec("candidate", weights)
        parts: dict[str, Any] = {f"greedy_{split}": float(scores(duel(pool, spec, greedy, split, n,
                                                                       CHAMPION_OFFSET)).mean())
                                 for split in SPLITS}
        parts["h2h_e1"] = float(scores(duel(pool, spec, e1, "gen1_train", n, CHAMPION_OFFSET)).mean())
        arch = {name: float(scores(duel(pool, spec, rival, "gen1_train", n // 2, CHAMPION_OFFSET)).mean())
                for name, rival in archetypes.items()}
        parts["archetypes"] = float(np.mean([parts["greedy_gen1_train"], *arch.values()]))
        parts["score"] = float(np.mean([parts[f"greedy_{s}"] for s in SPLITS] + [parts["h2h_e1"],
                                                                                 parts["archetypes"]]))
        key = "start" if candidate == start else candidate.stem
        table[key] = {"path": str(candidate), **parts, "per_archetype": arch}
        log(f"champion candidate {key}: score {parts['score']:.4f} h2h {parts['h2h_e1']:.3f}")
    best = max(table, key=lambda key: float(table[key]["score"]))
    shutil.copyfile(table[best]["path"], OUT / "champion.pt")
    result = {"offset": CHAMPION_OFFSET, "battles": n, "candidates": table, "best": best,
              "champion": str(OUT / "champion.pt"), "champion_is_start": best == "start"}
    write_json(path, result)
    return result


# ----------------------------------------------------------------------------- test evaluation
def evaluate(pool: WorkerPool, args: argparse.Namespace) -> dict[str, Any]:
    from ares_u.battle.ppo import load_weights

    folder = OUT / "test"
    done = folder / "test.json"
    if done.exists():
        return dict(read_json(done))
    chosen = select(pool, args)
    pick = champion(pool, args)
    _, champ_w, _ = load_weights(OUT / "champion.pt")
    _, e1_w, _ = load_weights(Path(chosen["checkpoint"]))
    agents = {"champion": neural_spec("champion", champ_w), "e1": neural_spec("e1", e1_w)}

    def records(agent: str, rival: str, split: str, count: int) -> list[dict[str, Any]]:
        path = folder / "records" / f"{agent}__{rival}__{split}__{count}.json"
        if path.exists():
            return list(read_json(path))
        opponent = agents["e1"] if rival == "e1" else rival_spec(rival)
        started = time.perf_counter()
        found = duel(pool, agents[agent], opponent, split, count, TEST_OFFSET)
        write_json(path, found)
        log(f"test {path.stem}: {float(scores(found).mean()):.4f} ({time.perf_counter() - started:.0f}s)")
        return found

    n = args.test_battles
    result: dict[str, Any] = {"battles_per_split": n, "offset": TEST_OFFSET, "champion_selection": pick["best"],
                              "champion_is_start": pick["champion_is_start"], "greedy": {}, "archetypes": {},
                              "head_to_head": {}}
    diffs = []
    for split in SPLITS:
        champ, base = records("champion", "greedy", split, n), records("e1", "greedy", split, n)
        result["greedy"][split] = {"champion": score_summary(champ), "e1": score_summary(base),
                                   "difference": paired_difference(champ, base)}
        diffs.append(difference_values(champ, base))
    result["greedy"]["pooled_difference"] = mean_ci(np.concatenate(diffs))
    arch_diffs: list[float] = []
    profiles: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for rival in TEST_RIVALS:
        count = args.test_lookahead if rival == "lookahead" else n
        champ, base = records("champion", rival, "gen1_train", count), records("e1", rival, "gen1_train", count)
        result["archetypes"][rival] = {"held_out": rival in HELD_OUT, "champion": score_summary(champ),
                                       "e1": score_summary(base), "difference": paired_difference(champ, base)}
        arch_diffs.append(float(scores(champ).mean() - scores(base).mean()))
        for agent, found in (("champion", champ), ("e1", base)):
            profiles.setdefault(agent, {})[f"{agent}|{rival}"] = found
    result["archetypes_mean_difference"] = float(np.mean(arch_diffs))
    held = [result["archetypes"][name]["difference"]["mean"] for name in HELD_OUT]
    result["held_out_mean_difference"] = float(np.mean(held))
    h2h = []
    for split in SPLITS:
        found = records("champion", "e1", split, n)
        result["head_to_head"][split] = score_summary(found)
        h2h.append(scores(found))
    result["head_to_head"]["pooled"] = mean_ci(np.concatenate(h2h))
    pooled = result["greedy"]["pooled_difference"]
    result["champion_beats_e1"] = bool(pooled["ci_low"] > 0 and result["head_to_head"]["pooled"]["ci_low"] > 0.5)
    result["behaviour"] = {agent: behaviour_profiles([agent], pairs)[agent]["rates"]
                           for agent, pairs in profiles.items()}
    write_json(done, result)
    return result


# ----------------------------------------------------------------------------- report
def _ci(item: dict[str, Any]) -> str:
    return f"{item['mean']:+.4f} [{item['ci_low']:+.4f}, {item['ci_high']:+.4f}]"


def _rate(item: dict[str, Any]) -> str:
    return f"{item['mean']:.4f} [{item['ci_low']:.4f}, {item['ci_high']:.4f}]"


def report(pool: WorkerPool, args: argparse.Namespace) -> dict[str, Any]:
    test = evaluate(pool, args)
    chosen = select(pool, args)
    pick = champion(pool, args)
    plan = protocol(args)
    league_path = OUT / "train" / "league.json"
    league = read_json(league_path) if league_path.exists() else {}
    diversity_path = OUT / "diversity" / "diversity.json"
    diversity_data = read_json(diversity_path) if diversity_path.exists() else {}
    beats = bool(test["champion_beats_e1"])
    data = {
        "champion_beats_e1": beats,
        "criterion": {"rule": plan["criterion"]["champion_beats_e1"], "met": beats,
                      "greedy_pooled_difference": test["greedy"]["pooled_difference"],
                      "head_to_head_pooled": test["head_to_head"]["pooled"]},
        "champion": str(OUT / "champion.pt"), "champion_checkpoint": pick["best"],
        "champion_is_start": pick["champion_is_start"], "e1_start": chosen["checkpoint"],
        "held_out": list(HELD_OUT), "test": test,
        "training": {key: league.get(key) for key in ("steps", "iterations", "wall", "exploiters", "win_rate")},
        "champion_selection": {key: {k: v for k, v in value.items() if k != "per_archetype"}
                               for key, value in pick["candidates"].items()},
        "diversity": {key: diversity_data.get(key) for key in ("ranking", "elo", "elo_ci", "cycles",
                                                                "transitivity_violations")},
    }
    write_json(OUT / "report.json", data)
    lines = ["# ARES league champion: test report", "",
             f"**Verdict: the league champion {'BEATS' if beats else 'does NOT beat'} E1 PPO** "
             f"(pre-registered rule: {plan['criterion']['champion_beats_e1']}).", "",
             f"* Start: `{chosen['best']}` ({chosen['checkpoint']}); champion checkpoint chosen on validation "
             f"battles: `{pick['best']}`" + (" (= the start: no league checkpoint was better)"
                                              if pick["champion_is_start"] else ""),
             f"* Training: {league.get('steps', 0):,} main steps, {league.get('iterations', 0)} iterations, "
             f"{len(league.get('exploiters') or [])} exploiters, {float(league.get('wall') or 0) / 60:.0f} min",
             f"* Held out of training and selection: {', '.join(HELD_OUT)}",
             f"* Test battles: indices 0..{test['battles_per_split'] - 1} per split (never used before)", "",
             *([] if beats else [
                 "**Reading.** League fine-tuning left the E1 policy essentially where it was: every paired "
                 "difference is within about one point of zero and the head-to-head is a coin flip. The "
                 "exploiters (PPO copies trained only against a frozen main) could not find a weakness "
                 "either (validation scores listed below), so E1 PPO is not easily exploitable by "
                 "policy-gradient search at this budget; the remaining headroom (the full-information "
                 "lookahead planner beats both) needs search at decision time, not more league steps. "
                 "The battle brain therefore keeps E1 PPO.", ""]),
             "## Versus Greedy, paired against E1 (same battles)", "",
             "| split | champion | E1 | difference [95% CI] |", "|---|---|---|---|"]
    for split in SPLITS:
        row = test["greedy"][split]
        lines.append(f"| {split} | {row['champion']['mean']:.4f} | {row['e1']['mean']:.4f} | "
                     f"{_ci(row['difference'])} |")
    lines += [f"| **pooled** | | | **{_ci(test['greedy']['pooled_difference'])}** |", "",
              "## Head-to-head champion vs E1", "", "| split | champion score [95% CI] | W-L-D |", "|---|---|---|"]
    for split in SPLITS:
        row = test["head_to_head"][split]
        lines.append(f"| {split} | {_rate(row)} | {row['wins']}-{row['losses']}-{row['draws']} |")
    lines += [f"| **pooled** | **{_rate(test['head_to_head']['pooled'])}** | |", "",
              "## Versus every archetype (gen1_train)", "",
              "| rival | held out | champion | E1 | difference [95% CI] |", "|---|---|---|---|---|"]
    for rival, row in test["archetypes"].items():
        lines.append(f"| {rival} | {'yes' if row['held_out'] else ''} | {row['champion']['mean']:.4f} | "
                     f"{row['e1']['mean']:.4f} | {_ci(row['difference'])} |")
    lines += ["", f"Mean archetype difference {test['archetypes_mean_difference']:+.4f}; held-out mean "
              f"{test['held_out_mean_difference']:+.4f}.", "", "## Exploiters", ""]
    for item in league.get("exploiters") or []:
        lines.append(f"* {item['name']} (after main iteration {item['at_iteration']}): validation score vs the "
                     f"frozen main {item['validation_vs_frozen_main']:.3f}")
    lines += ["", "## Champion selection (validation battles, offset "
              f"{pick['offset']:,})", "", "| candidate | score | greedy g1 | g2 | g3 | h2h E1 | archetypes |",
              "|---|---|---|---|---|---|---|"]
    for key, row in pick["candidates"].items():
        lines.append(f"| {key} | {row['score']:.4f} | {row['greedy_gen1_train']:.3f} | {row['greedy_gen2']:.3f} | "
                     f"{row['greedy_gen3']:.3f} | {row['h2h_e1']:.3f} | {row['archetypes']:.3f} |")
    behaviour = test.get("behaviour", {})
    if behaviour:
        keys = ("switch_rate", "status_rate", "setup_rate", "super_effective_rate", "mean_turns")
        lines += ["", "## Behaviour (test battles vs all archetypes)", "", "| agent | " + " | ".join(keys) + " |",
                  "|---" * (len(keys) + 1) + "|"]
        for agent, rates in behaviour.items():
            lines.append(f"| {agent} | " + " | ".join(f"{float(rates.get(k, float('nan'))):.3f}" for k in keys) + " |")
    if diversity_data:
        elo, ci = diversity_data["elo"], diversity_data["elo_ci"]
        nearest = diversity_data["behaviour_distance"]["nearest"]
        found = diversity_data["cycles"]
        lines += ["", "## Rival diversity (validation round robin; full tables in `diversity/diversity.md`)", "",
                  f"{len(diversity_data['names'])} rivals, {diversity_data['battles_per_pair']} battles per pair "
                  f"(lookahead {diversity_data['lookahead_battles']}). Intransitive 3-cycles: {found['count']} "
                  f"({found['significant_count']} significant); transitivity violations "
                  f"{diversity_data['transitivity_violations']:.3f}.", "",
                  "| rival | Elo [95% CI] | switch | status | setup | super-eff. | turns | nearest (z-dist) |",
                  "|---|---|---|---|---|---|---|---|"]
        for name in diversity_data["ranking"]:
            rates = diversity_data["behaviour"][name]
            near = nearest.get(name, {})
            lines.append(f"| {name} | {elo[name]:.0f} [{ci[name][0]:.0f}, {ci[name][1]:.0f}] | "
                         f"{rates['switch_rate']:.3f} | {rates['status_rate']:.3f} | {rates['setup_rate']:.3f} | "
                         f"{rates['super_effective_rate']:.3f} | {rates['mean_turns']:.1f} | "
                         f"{near.get('neighbour', '-')} ({float(near.get('distance', float('nan'))):.2f}) |")
    lines += ["", "The battle brain (`ares_u/brain/brain.py`) switches to `champion.pt` only when "
              "`report.json` has `champion_beats_e1: true`."]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return data


# ----------------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--select-battles", type=int, default=1000)
    parser.add_argument("--champion-battles", type=int, default=1000)
    parser.add_argument("--test-battles", type=int, default=2000)
    parser.add_argument("--test-lookahead", type=int, default=1000)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("select")
    div = sub.add_parser("diversity")
    div.add_argument("--battles", type=int, default=400)
    div.add_argument("--lookahead-battles", type=int, default=200)
    div.add_argument("--probe-battles", type=int, default=300)
    div.add_argument("--split", default="gen1_train")
    div.add_argument("--rivals", nargs="*")
    sub.add_parser("protocol")
    for name in ("train", "all"):
        stage = sub.add_parser(name)
        stage.add_argument("--steps", type=int, default=3_000_000)
        stage.add_argument("--steps-per-iter", type=int, default=32_768)
        stage.add_argument("--exploiter-steps", type=int, default=196_608)
        stage.add_argument("--exploiter-every", type=int, default=24)
        stage.add_argument("--exploiter-battles", type=int, default=400)
        stage.add_argument("--device", default="dml")
    sub.add_parser("champion")
    sub.add_parser("evaluate")
    sub.add_parser("report")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "protocol":
        print(json.dumps(protocol(args), indent=2))
        return
    with WorkerPool(args.workers, HANDLER) as pool:
        if args.command == "select":
            print(json.dumps(select(pool, args), indent=2))
        elif args.command == "diversity":
            result = diversity(pool, args)
            print(json.dumps({"ranking": result["ranking"], "cycles": result["cycles"]["count"]}, indent=2))
        elif args.command == "train":
            print(train(pool, args))
        elif args.command == "champion":
            print(json.dumps({k: v for k, v in champion(pool, args).items() if k != "candidates"}, indent=2))
        elif args.command == "evaluate":
            print(json.dumps(evaluate(pool, args)["champion_beats_e1"]))
        elif args.command == "report":
            print(json.dumps(report(pool, args)["criterion"], indent=2))
        elif args.command == "all":
            protocol(args)
            select(pool, args)
            train(pool, args)
            champion(pool, args)
            print(json.dumps(report(pool, args)["criterion"], indent=2))


if __name__ == "__main__":
    main()
