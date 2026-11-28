"""Paired Stadium evaluation of the battle brain (ground truth: who wins the battle).

    python -m ares_u.brain.evaluate run --splits gen1_heldout gen2 gen3 --battles 2000 \
        --opponents greedy prior --agents brain policy strategy campaign native --workers 3
    python -m ares_u.brain.evaluate run --opponents lookahead --battles 400 ...   (expensive opponent)
    python -m ares_u.brain.evaluate tune --battles 600          (strategy weight, validation split only)
    python -m ares_u.brain.evaluate report

Agents: ``brain`` (E1 policy + strategy), ``policy`` (raw E1 policy through the BattleView path),
``strategy`` (strategic layer alone), ``campaign`` (Stadium port of the campaign heuristic) and
``native`` (E1 policy on its native observation: checks that the view path loses nothing).
Score = (win + draw/2); battles ``2p`` and ``2p+1`` are the same team pair with sides swapped, so the
statistical unit is the team pair: means and paired differences get 95 % bootstrap CIs over pairs
and two-sided sign-flip p-values (``ares_u.battle.paired``), Holm-corrected over the primary family.
Results: ``artifacts/brain/eval/per_battle.json`` (resumable per agent/split/opponent),
``summary.json`` and ``report.md``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ares_u.battle.paired import bootstrap_mean_ci, holm, sign_flip_p
from ares_u.battle.rollout import WorkerPool

from .brain import DEFAULT_CHECKPOINT, STRATEGY_WEIGHT

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "brain" / "eval"
HANDLER = "ares_u.brain.eval_tasks:handle"
CHUNK = 50
TEST_SPLITS = ("gen1_heldout", "gen2", "gen3")
PRIMARY = (("brain", "policy"), ("brain", "strategy"), ("brain", "campaign"), ("strategy", "campaign"),
           ("policy", "native"))


def agent_spec(name: str, weight: float = STRATEGY_WEIGHT) -> dict[str, Any]:
    if name in ("brain", "policy", "strategy"):
        return {"brain": name, "weight": weight, "checkpoint": str(DEFAULT_CHECKPOINT), "name": name}
    if name.startswith("brain_w"):
        return {"brain": "brain", "weight": float(name[len("brain_w"):]), "checkpoint": str(DEFAULT_CHECKPOINT),
                "name": name}
    if name.startswith("search"):
        return {"search": search_config(name), "weight": weight, "checkpoint": str(DEFAULT_CHECKPOINT), "name": name}
    if name == "campaign":
        return {"campaign": True}
    if name == "native":
        return {"native": str(DEFAULT_CHECKPOINT)}
    if name in ("greedy", "prior", "random"):
        return {"heuristic": name}
    raise ValueError(f"unknown agent {name}")


SEARCH_KEYS = {"p": ("prior_weight", float), "w": ("max_worlds", int), "d": ("depth", int),
               "n": ("foe_noise", float), "b": ("budget_ms", float), "l": ("leaf_scale", float)}
EVAL_SEARCH = {"min_worlds": 1, "max_worlds": 6, "budget_ms": None, "depth": 6}  # fixed worlds: reproducible
ARCHETYPE_OPPONENTS = ("stall", "setup", "pivot", "gambler", "disruptor", "nash")


def search_config(name: str) -> dict[str, Any]:
    """``search`` / ``search_p1_w8_d4_n0.1_b150``: SearchConfig fields from the agent name."""
    config: dict[str, Any] = dict(EVAL_SEARCH)
    for token in name.split("_")[1:]:
        key, value = token[:1], token[1:]
        if key in SEARCH_KEYS and value:
            field_name, kind = SEARCH_KEYS[key]
            config[field_name] = kind(value)
    if config.get("budget_ms") is not None:
        config["min_worlds"] = 2
    return config


def opponent_spec(name: str, lookahead: int) -> dict[str, Any]:
    if name == "lookahead":
        return {"lookahead": lookahead}
    if name in ARCHETYPE_OPPONENTS:
        return {"archetype": name}
    if name in ("greedy", "prior", "random"):
        return {"heuristic": name}
    return agent_spec(name)


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)


def play(pool: WorkerPool, agent: dict[str, Any], opponent: dict[str, Any], split: str, battles: int,
         start: int = 0) -> list[dict[str, Any]]:
    indices = list(range(start, start + battles))
    tasks = [{"type": "evaluate", "split": split, "indices": indices[offset:offset + CHUNK], "seed": 0,
              "agent": agent, "opponent": opponent, "concurrency": 32} for offset in range(0, len(indices), CHUNK)]
    return sorted((record for result in pool.map(tasks) for record in result), key=lambda row: int(row["index"]))


def run(args: argparse.Namespace) -> Path:
    out = OUT / (args.file or "per_battle.json")
    data = read(out)
    data.setdefault("results", {})
    data.setdefault("meta", {})
    with WorkerPool(args.workers, HANDLER) as pool:
        for opponent in args.opponents:
            for split in args.splits:
                for name in args.agents:
                    key = f"{name}|{split}|{opponent}"
                    have = data["results"].get(key)
                    if have is not None and len(have) >= args.battles:
                        continue
                    started = time.perf_counter()
                    records = play(pool, agent_spec(name, args.weight), opponent_spec(opponent, args.lookahead),
                                   split, args.battles)
                    data["results"][key] = [row["score"] for row in records]
                    data["meta"][key] = {"seconds": round(time.perf_counter() - started, 1),
                                         "turns": float(np.mean([row["turns"] for row in records])),
                                         "switch_rate": float(np.sum([row["switches"] for row in records]) /
                                                              max(1, np.sum([row["voluntary"] for row in records]))),
                                         "ineffective": int(np.sum([row["ineffective"] for row in records]))}
                    timed = [row for row in records if "ms_mean" in row]
                    if timed:
                        data["meta"][key]["ms_mean"] = round(float(np.mean([row["ms_mean"] for row in timed])), 1)
                        data["meta"][key]["ms_p95"] = round(float(np.max([row["ms_p95"] for row in timed])), 1)
                    write(out, data)
                    score = float(np.mean(data["results"][key]))
                    print(f"[brain-eval] {key}: {score:.4f} over {len(records)} battles "
                          f"({data['meta'][key]['seconds']} s)", flush=True)
    return out


def contrast_pairs(agents: set[str] | dict[str, Any]) -> list[tuple[str, str]]:
    """The primary family plus every search variant against the brain it searches on top of."""
    extra = [(name, "brain") for name in sorted(agents) if name.startswith("search")]
    return list(PRIMARY) + extra


def pairs(scores: list[float]) -> NDArray[np.float64]:
    values = np.asarray(scores, dtype=np.float64)
    usable = values.size - values.size % 2
    return np.asarray(values[:usable].reshape(-1, 2).mean(axis=1), dtype=np.float64)


def summarize(data: dict[str, Any]) -> dict[str, Any]:
    results: dict[str, list[float]] = data.get("results", {})
    cells: dict[str, Any] = {}
    groups: dict[tuple[str, str], dict[str, list[float]]] = {}
    for key, scores in results.items():
        agent, split, opponent = key.split("|")
        groups.setdefault((split, opponent), {})[agent] = scores
        unit = pairs(scores)
        low, high = bootstrap_mean_ci(unit)
        cells[key] = {"agent": agent, "split": split, "opponent": opponent, "battles": len(scores),
                      "score": float(np.mean(scores)), "ci": [low, high], **data.get("meta", {}).get(key, {})}
    contrasts: list[dict[str, Any]] = []
    all_agents = {name for agents in groups.values() for name in agents}
    for (split, opponent), agents in sorted(groups.items()):
        for first, second in contrast_pairs(all_agents):
            if first in agents and second in agents:
                size = min(len(agents[first]), len(agents[second]))
                diff = pairs(agents[first][:size]) - pairs(agents[second][:size])
                low, high = bootstrap_mean_ci(diff)
                contrasts.append({"split": split, "opponent": opponent, "first": first, "second": second,
                                  "pairs": int(diff.size), "diff": float(diff.mean()), "ci": [low, high],
                                  "p": sign_flip_p(diff)})
    # pooled over the test splits (same opponent): concatenated team pairs
    for opponent in sorted({key[1] for key in groups}):
        for first, second in contrast_pairs(all_agents):
            diffs = []
            for split in TEST_SPLITS:
                agents = groups.get((split, opponent), {})
                if first in agents and second in agents:
                    size = min(len(agents[first]), len(agents[second]))
                    diffs.append(pairs(agents[first][:size]) - pairs(agents[second][:size]))
            if len(diffs) == len(TEST_SPLITS):
                diff = np.concatenate(diffs)
                low, high = bootstrap_mean_ci(diff)
                contrasts.append({"split": "test_pooled", "opponent": opponent, "first": first, "second": second,
                                  "pairs": int(diff.size), "diff": float(diff.mean()), "ci": [low, high],
                                  "p": sign_flip_p(diff)})
    pooled = [item for item in contrasts if item["split"] == "test_pooled"]
    for item, adjusted in zip(pooled, holm([item["p"] for item in pooled])):
        item["p_holm"] = adjusted
    pooled_cells: dict[str, Any] = {}
    for opponent in sorted({key[1] for key in groups}):
        for agent in sorted({name for agents in groups.values() for name in agents}):
            parts = [groups.get((split, opponent), {}).get(agent) for split in TEST_SPLITS]
            if all(part is not None for part in parts):
                unit = np.concatenate([pairs(part) for part in parts if part is not None])
                low, high = bootstrap_mean_ci(unit)
                pooled_cells[f"{agent}|test_pooled|{opponent}"] = {"score": float(unit.mean()), "ci": [low, high],
                                                                   "pairs": int(unit.size)}
    return {"cells": cells, "pooled": pooled_cells, "contrasts": contrasts}


def markdown(summary: dict[str, Any]) -> str:
    lines = ["# Battle brain: paired Stadium evaluation", "",
             "Score = (wins + draws/2)/N vs the opponent; 95 % bootstrap CI over team pairs (each pair = both "
             "seatings). Test splits: gen1_heldout (Gen-1 species sets never used in E1 training), gen2, gen3 "
             "(species never seen). Agents: brain = E1 policy + strategy; policy = raw E1 policy through the "
             "BattleView path; strategy = strategic layer alone; campaign = Stadium port of the campaign "
             "heuristic; native = E1 policy on its native observation.", ""]
    cells = summary["cells"]
    opponents = sorted({cell["opponent"] for cell in cells.values()})
    agents = sorted({cell["agent"] for cell in cells.values()})
    splits = sorted({cell["split"] for cell in cells.values()})
    for opponent in opponents:
        lines += [f"## vs {opponent}", "", "| agent | " + " | ".join(splits) + " | test pooled |",
                  "|---|" + "---|" * (len(splits) + 1)]
        for agent in agents:
            row = [agent]
            for split in splits:
                cell = cells.get(f"{agent}|{split}|{opponent}")
                row.append("" if cell is None else
                           f"{cell['score']:.3f} [{cell['ci'][0]:.3f}, {cell['ci'][1]:.3f}] (n={cell['battles']})")
            pooled = summary["pooled"].get(f"{agent}|test_pooled|{opponent}")
            row.append("" if pooled is None else
                       f"{pooled['score']:.3f} [{pooled['ci'][0]:.3f}, {pooled['ci'][1]:.3f}]")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    lines += ["## Paired contrasts (first - second)", "",
              "| split | opponent | contrast | pairs | diff | 95% CI | p (sign-flip) | p Holm |", "|---|---|---|---|---|---|---|---|"]
    for item in summary["contrasts"]:
        lines.append(f"| {item['split']} | {item['opponent']} | {item['first']} - {item['second']} | {item['pairs']} | "
                     f"{item['diff']:+.4f} | [{item['ci'][0]:+.4f}, {item['ci'][1]:+.4f}] | {item['p']:.4f} | "
                     f"{item.get('p_holm', float('nan')):.4f} |")
    return "\n".join(lines) + "\n"


def report(args: argparse.Namespace) -> Path:
    data = read(OUT / (args.file or "per_battle.json"))
    summary = summarize(data)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    path = OUT / "report.md"
    text = markdown(summary)
    path.write_text(text, encoding="utf-8")
    tuning = summarize(read(OUT / "tuning.json"))
    games = {path.stem.split("_")[0]: json.loads(path.read_text(encoding="utf-8"))
             for path in sorted((OUT.parent / "game_check").glob("*_summary.json"))}
    full = {"default_mode": "learned", "strategy_weight": STRATEGY_WEIGHT, "checkpoint": str(DEFAULT_CHECKPOINT),
            "test": summary, "tuning_gen1_train": tuning["cells"], "game_check": games}
    (OUT.parent / "report.json").write_text(json.dumps(full, indent=1), encoding="utf-8")
    extra = ["", "## Tuning (validation split gen1_train only)", "",
             "| agent | opponent | score | 95% CI | battles |", "|---|---|---|---|---|"]
    for cell in sorted(tuning["cells"].values(), key=lambda item: (item["opponent"], item["agent"])):
        extra.append(f"| {cell['agent']} | {cell['opponent']} | {cell['score']:.4f} | "
                     f"[{cell['ci'][0]:.3f}, {cell['ci'][1]:.3f}] | {cell['battles']} |")
    extra += ["", f"Chosen strategy weight: {STRATEGY_WEIGHT:g} (best mean over greedy+prior on gen1_train)."]
    for game, table in games.items():
        extra += ["", f"## Real cartridge check: {game} (same checkpoint, ARES_BATTLE_BRAIN learned vs heuristic)", "",
                  "| mode | frames | battles | trainer | won | lost | caught | faints | HP lost/battle | "
                  "HP lost frac | trainer HP lost frac | brain decisions | fallbacks |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for mode, row in table.items():
            extra.append(f"| {mode} | {row['frames']} | {row['battles']} | {row['trainer_battles']} | {row['won']} | "
                         f"{row['lost']} | {row['caught']} | {row['faints']} | {row['hp_lost_mean']} | "
                         f"{row['hp_lost_frac_mean']} | {row['trainer_hp_lost_frac_mean']} | "
                         f"{row['learned_decisions']}/{row['decisions']} | {row['fallbacks']} |")
    for path in sorted((OUT.parent / "game_check").glob("paired_summary*.json")):
        paired = json.loads(path.read_text(encoding="utf-8"))
        extra += ["", f"## In-game paired comparison: {path.stem} (same battle start, brain vs heuristic)", "",
                  f"Files: {', '.join(paired.get('files', [])) or 'all *_paired_*.json'}. Unique battle starts "
                  f"{paired['unique_battles']}, brain decided >= 1 turn in {paired['brain_decided']}, deferred to the "
                  f"heuristic throughout (captures, story escapes) {paired['deferred_only']}, invalid (arm rewound or "
                  f"unfinished) {len(paired.get('invalid', []))}. Score per battle = 1 (not lost) + fraction of party HP "
                  "kept; difference learned - heuristic, 95% bootstrap CI.", "",
                  "| subset | n | score diff | 95% CI | HP saved frac | 95% CI | learned better | heuristic better | "
                  "ties | losses L/H | turns L/H |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for key in ("all", "trainer", "wild", "firered", "emerald"):
            row = paired.get(key)
            if not row or not row["n"]:
                continue
            extra.append(f"| {key} | {row['n']} | {row['score_diff']:+.4f} | [{row['ci95'][0]:+.3f}, {row['ci95'][1]:+.3f}] | "
                         f"{row['hp_saved_frac']:+.4f} | [{row['hp_saved_ci95'][0]:+.3f}, {row['hp_saved_ci95'][1]:+.3f}] | "
                         f"{row['learned_better']} | {row['heuristic_better']} | {row['ties']} | "
                         f"{row['learned_losses']}/{row['heuristic_losses']} | {row['turns_learned']}/{row['turns_heuristic']} |")
    search_lines, search_summary = search_section()
    extra += search_lines
    if search_summary:
        full["search"] = search_summary
        (OUT.parent / "report.json").write_text(json.dumps(full, indent=1), encoding="utf-8")
    notes = OUT.parent / "conclusions.md"  # hand-written reading of the numbers above
    if notes.is_file():
        extra += ["", notes.read_text(encoding="utf-8").rstrip()]
    extra.append("")
    (OUT.parent / "report.md").write_text(text + chr(10).join(extra), encoding="utf-8")
    return OUT.parent / "report.md"


def search_section() -> tuple[list[str], dict[str, Any]]:
    """Report lines for the decision-time search (``search_eval.json``, ``tuning_search.json``, timing)."""
    path = OUT / "search_eval.json"
    if not path.exists():
        return [], {}
    data = read(path)
    results: dict[str, list[float]] = data.get("results", {})
    meta: dict[str, Any] = data.get("meta", {})
    opponents = sorted({key.split("|")[2] for key in results})
    rows: list[dict[str, Any]] = []
    for opponent in opponents:
        diffs = []
        for split in TEST_SPLITS:
            first, second = results.get(f"search|{split}|{opponent}"), results.get(f"brain|{split}|{opponent}")
            if first is None or second is None:
                continue
            size = min(len(first), len(second))
            diff = pairs(first[:size]) - pairs(second[:size])
            diffs.append(diff)
            low, high = bootstrap_mean_ci(diff)
            rows.append({"opponent": opponent, "split": split, "brain": float(np.mean(second[:size])),
                         "search": float(np.mean(first[:size])), "battles": size, "diff": float(diff.mean()),
                         "ci": [low, high], "p": sign_flip_p(diff),
                         "ms_mean": meta.get(f"search|{split}|{opponent}", {}).get("ms_mean")})
        if len(diffs) == len(TEST_SPLITS):
            diff = np.concatenate(diffs)
            low, high = bootstrap_mean_ci(diff)
            rows.append({"opponent": opponent, "split": "test_pooled", "diff": float(diff.mean()), "ci": [low, high],
                         "p": sign_flip_p(diff), "pairs": int(diff.size)})
    pooled = [row for row in rows if row["split"] == "test_pooled"]
    for row, adjusted in zip(pooled, holm([row["p"] for row in pooled])):
        row["p_holm"] = adjusted
    # pre-registered default criterion: every non-self opponent, clustered by team pair (the same team pairs
    # meet every opponent, so the per-pair diff is averaged over opponents before the bootstrap)
    rivals = [opponent for opponent in opponents if opponent != "brain"]
    clustered = []
    for split in TEST_SPLITS:
        stack_rows = []
        for opponent in rivals:
            first, second = results.get(f"search|{split}|{opponent}"), results.get(f"brain|{split}|{opponent}")
            if first is not None and second is not None:
                size = min(len(first), len(second))
                stack_rows.append(pairs(first[:size]) - pairs(second[:size]))
        if len(stack_rows) == len(rivals) and stack_rows:
            size = min(len(row) for row in stack_rows)
            clustered.append(np.mean([row[:size] for row in stack_rows], axis=0))
    if clustered and len(clustered) == len(TEST_SPLITS):
        diff = np.concatenate(clustered)
        low, high = bootstrap_mean_ci(diff)
        rows.append({"opponent": f"all {len(rivals)} rivals (clustered by team pair)", "split": "test_pooled",
                     "diff": float(diff.mean()), "ci": [low, high], "p": sign_flip_p(diff), "pairs": int(diff.size)})
    timing_path = OUT / "search_timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
    tuning = read(OUT / "tuning_search.json").get("results", {})
    tuned: list[str] = []
    for name in sorted({key.split("|")[0] for key in tuning if key.startswith("search")}):
        parts = [pairs(tuning[f"{name}|gen1_train|{opp}"]) - pairs(tuning[f"brain|gen1_train|{opp}"])
                 for opp in ("greedy", "prior") if f"{name}|gen1_train|{opp}" in tuning and
                 f"brain|gen1_train|{opp}" in tuning]
        if parts:
            diff = np.concatenate(parts)
            low, high = bootstrap_mean_ci(diff)
            tuned.append(f"| {name} | {diff.mean():+.4f} | [{low:+.4f}, {high:+.4f}] | {diff.size} |")
    lines = ["", "## Decision-time search (ares_u/brain/search.py)", "",
             "SearchBrain = BattleBrain prior (E1 log pi + w x strategy value) + belief-sampled, depth-limited Monte "
             "Carlo over the Stadium engine: each world resamples the foe's unrevealed moves (level-up learnset at its "
             "level), IVs, nature and ability and its unseen team mates (species of the game's generations); every "
             "candidate is played in every world with common random numbers (foe reply Greedy, 25 % random; then Greedy "
             "both sides for 6 turns; leaf = HP margin); choice = argmax Q + 0.3 log softmax(prior). Evaluation uses a "
             "fixed 6 worlds per decision (reproducible); the campaign uses a 150 ms budget. Paired difference "
             "search - brain over team pairs, 95 % bootstrap CI, sign-flip p, Holm over the opponents (pooled rows).", "",
             "| opponent | split | brain | search | diff | 95% CI | p | p Holm | ms/decision |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['opponent']} | {row['split']} | {row.get('brain', float('nan')):.3f} | "
                     f"{row.get('search', float('nan')):.3f} | {row['diff']:+.4f} | [{row['ci'][0]:+.4f}, "
                     f"{row['ci'][1]:+.4f}] | {row['p']:.4f} | {row.get('p_holm', float('nan')):.4f} | "
                     f"{row.get('ms_mean') or ''} |")
    if tuned:
        lines += ["", "Tuning (validation split gen1_train only, vs greedy + prior pooled, search variant - brain):", "",
                  "| variant | diff | 95% CI | pairs |", "|---|---|---|---|"] + tuned
    if timing:
        lines += ["", f"Real-time check (150 ms budget, {timing.get('load', '')}): {timing.get('decisions')} decisions, "
                  f"total mean {timing.get('ms_mean')} ms, p95 {timing.get('ms_p95')} ms, max {timing.get('ms_max')} ms; "
                  f"search part mean {timing.get('search_ms_mean')} ms, p95 {timing.get('search_ms_p95')} ms; "
                  f"{timing.get('worlds_mean')} worlds per decision."]
    return lines, {"rows": rows, "timing": timing}


def tune(args: argparse.Namespace) -> Path:
    """Strategy weight on the validation split ``gen1_train`` only (never on the test splits)."""
    args.splits = ["gen1_train"]
    args.agents = [f"brain_w{weight:g}" for weight in args.weights] + ["policy", "strategy"]
    args.file = "tuning.json"
    return run(args)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("run", "tune", "report"))
    parser.add_argument("--splits", nargs="+", default=list(TEST_SPLITS))
    parser.add_argument("--agents", nargs="+", default=["brain", "policy", "strategy", "campaign", "native"])
    parser.add_argument("--opponents", nargs="+", default=["greedy", "prior"])
    parser.add_argument("--battles", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--lookahead", type=int, default=8)
    parser.add_argument("--weight", type=float, default=STRATEGY_WEIGHT)
    parser.add_argument("--weights", type=float, nargs="+", default=[1.0, 2.0, 4.0, 8.0])
    parser.add_argument("--file", default="")
    args = parser.parse_args(argv)
    if args.stage == "run":
        print(run(args))
    elif args.stage == "tune":
        print(tune(args))
    else:
        print(report(args))


if __name__ == "__main__":
    main()
