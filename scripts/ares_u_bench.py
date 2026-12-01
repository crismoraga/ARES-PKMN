"""Benchmark of knowledge transfer for the ARES-U universal agent: conditions x seeds, run in parallel.

Does the knowledge learned in one game (type effectiveness, menu meanings, yes/no answers, heal procedure,
exploration priorities, skill beliefs) make the agent better in another game?  This script answers it with a
grid of independent runs of ``scripts.ares_u_universal run`` and a statistical report.

Examples::

    python -m scripts.ares_u_bench run --tag t1 --game cristal --conditions notextbook-empty,notextbook-transfer \\
        --seeds 5 --frames 400000 --jobs 5 --source-kb artifacts/universal/kb_rojo_snapshot.json
    python -m scripts.ares_u_bench report --tag t1 --game cristal

Conditions (``<flags>-<kb>``): ``empty`` / ``transfer`` use the full agent (battle brain + textbook chart);
``notextbook-*`` add ``--no-textbook`` (implies ``--no-brain``): type knowledge only from what was measured in
play, so a built-in chart cannot hide what was (not) learned; ``nobrain-*`` only drop the battle brain.
Every run: ``--no-publish --kb-save never --fresh-memory``, its own run id ``bench-<tag>-<game>-<cond>-s<seed>`` and its
own copy of the source KB inside its run dir, so no shared file is ever modified.

``report`` writes ``artifacts/universal/bench/<tag>.md`` and ``.json`` (median/IQR of frames-to-milestone with reach
rates, battle metrics, Mann-Whitney U and a bootstrap 95% CI per metric, and a verdict in Spanish).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UNIVERSAL = ROOT / "artifacts" / "universal"
RUNS = UNIVERSAL / "runs"
BENCH = UNIVERSAL / "bench"
DEFAULT_SOURCE_KB = UNIVERSAL / "kb_rojo_snapshot.json"

# condition -> extra flags of the runner.  The KB flags (--kb / --kb-empty) are added from the condition's suffix.
FLAGS = {"": [], "notextbook": ["--no-textbook"], "nobrain": ["--no-brain"]}
KB_KINDS = ("empty", "transfer")

def run_id_re(tag: str) -> re.Pattern[str]:
    """Run ids of one tag (the tag may itself contain dashes, so it is matched literally)."""
    prefixes = "|".join(p for p in FLAGS if p)
    return re.compile(rf"^bench-{re.escape(tag)}-(?P<game>[a-z0-9]+)-(?P<cond>(?:(?:{prefixes})-)?(?:empty|transfer))-s(?P<seed>\d+)$")

MILESTONE_HINT = ("starter", "left_new_bark", "first_battle_won", "first_heal", "cherrygrove", "mr_pokemon_house",
                  "rival_beaten", "violet", "zephyr_badge")


# ====================================================================== run
def parse_condition(cond: str) -> tuple[str, str]:
    """``notextbook-transfer`` -> (``notextbook``, ``transfer``)."""
    prefix, _, kind = cond.rpartition("-")
    if kind not in KB_KINDS or prefix not in FLAGS:
        raise SystemExit(f"unknown condition {cond!r}: use [{'|'.join(p for p in FLAGS if p)}-]{{empty|transfer}}")
    return prefix, kind


def run_id_of(tag: str, game: str, cond: str, seed: int) -> str:
    return f"bench-{tag}-{game}-{cond}-s{seed}"


def build_command(tag: str, game: str, cond: str, seed: int, frames: int, source_kb: Path, runs_dir: Path = RUNS,
                  seconds: float = 1e12, python: str | None = None) -> tuple[list[str], Path | None]:
    """Runner command of one grid cell and the per-run KB copy it needs (``None`` for an empty KB)."""
    prefix, kind = parse_condition(cond)
    run_id = run_id_of(tag, game, cond, seed)
    run_dir = runs_dir / run_id
    kb_copy = run_dir / "kb_in.json"
    cmd = [python or sys.executable, "-m", "scripts.ares_u_universal", "run", "--game", game, "--run-id", run_id,
           "--no-publish", "--kb-save", "never", "--fresh-memory", "--seed", str(seed), "--frames", str(frames),
           "--seconds", str(seconds), "--kb", str(kb_copy)]
    if kind == "empty":
        cmd.append("--kb-empty")  # the (nonexistent) copy path only gives the KB a private home
    cmd += FLAGS[prefix]
    return cmd, (kb_copy if kind == "transfer" else None)


@dataclass
class Job:
    run_id: str
    cond: str
    seed: int
    cmd: list[str]
    kb_copy: Path | None
    run_dir: Path
    rc: int | None = None
    wall_s: float = 0.0
    skipped: bool = False


def plan_jobs(tag: str, game: str, conds: list[str], seeds: list[int], frames: int, source_kb: Path,
              runs_dir: Path = RUNS, seconds: float = 1e12, python: str | None = None) -> list[Job]:
    jobs = []
    for seed in seeds:           # seeds outermost: a partial grid is still balanced between conditions
        for cond in conds:
            cmd, kb_copy = build_command(tag, game, cond, seed, frames, source_kb, runs_dir, seconds, python)
            run_id = run_id_of(tag, game, cond, seed)
            jobs.append(Job(run_id, cond, seed, cmd, kb_copy, runs_dir / run_id))
    return jobs


def run_complete(run_dir: Path, frames: int) -> bool:
    try:
        report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return bool(report.get("frames", 0) >= frames) and (run_dir / "done.json").exists()


def execute(job: Job, source_kb: Path, frames: int, skip_done: bool, lock: threading.Lock) -> Job:
    if skip_done and run_complete(job.run_dir, frames):
        job.skipped, job.rc = True, 0
        return job
    if job.run_dir.exists():
        assert job.run_id.startswith("bench-"), job.run_id  # only ever delete our own run dirs
        shutil.rmtree(job.run_dir)
    job.run_dir.mkdir(parents=True)
    if job.kb_copy is not None:
        shutil.copyfile(source_kb, job.kb_copy)
    started = time.time()
    with (job.run_dir / "stdout.txt").open("w", encoding="utf-8") as out:
        proc = subprocess.run(job.cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, check=False)
    job.rc, job.wall_s = proc.returncode, round(time.time() - started, 1)
    (job.run_dir / "done.json").write_text(json.dumps({"rc": job.rc, "wall_s": job.wall_s}), encoding="utf-8")
    with lock:
        print(f"[bench] {job.run_id} rc={job.rc} {job.wall_s:.0f}s", flush=True)
    return job


def cmd_run(args: argparse.Namespace) -> int:
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for cond in conds:
        parse_condition(cond)
    seeds = list(range(args.seed0, args.seed0 + args.seeds)) if args.seeds_list is None else \
        [int(s) for s in args.seeds_list.split(",")]
    source_kb = Path(args.source_kb)
    if any(parse_condition(c)[1] == "transfer" for c in conds) and not source_kb.exists():
        raise SystemExit(f"source KB not found: {source_kb}")
    jobs = plan_jobs(args.tag, args.game, conds, seeds, args.frames, source_kb, RUNS, args.seconds)
    if args.dry_run:
        for job in jobs:
            print(" ".join(job.cmd))
        return 0
    BENCH.mkdir(parents=True, exist_ok=True)
    manifest_path = BENCH / f"{args.tag}.manifest.json"
    manifest = {"tag": args.tag, "game": args.game, "conditions": conds, "seeds": seeds, "frames": args.frames,
                "source_kb": str(source_kb), "jobs": args.jobs, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"[bench] {len(jobs)} runs ({len(conds)} conditions x {len(seeds)} seeds), {args.frames} frames each, "
          f"{args.jobs} in parallel", flush=True)
    started = time.time()
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        done = list(pool.map(lambda j: execute(j, source_kb, args.frames, args.skip_done, lock), jobs))
    manifest.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_s": round(time.time() - started, 1),
                     "runs": [{"run_id": j.run_id, "cond": j.cond, "seed": j.seed, "rc": j.rc, "wall_s": j.wall_s,
                               "skipped": j.skipped} for j in done]})
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    failed = [j.run_id for j in done if j.rc != 0]
    print(f"[bench] done in {manifest['wall_s']:.0f}s; failed: {failed or 'none'}", flush=True)
    return 1 if failed else 0


# ====================================================================== report: data
@dataclass
class RunResult:
    run_id: str
    game: str
    cond: str
    seed: int
    frames: int
    milestones: dict[str, int]                 # name -> frame (reached only)
    stats: dict[str, float]
    wall_s: float = 0.0
    use_textbook: bool | None = None
    use_brain: bool | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def metrics(self) -> dict[str, float]:
        """Per-run battle / efficiency metrics (nan when the denominator is empty)."""
        st = self.stats
        nan = math.nan

        def ratio(num: float, den: float) -> float:
            return num / den if den > 0 else nan
        wasted = (st.get("walk_blocked", 0) + st.get("random_steps", 0) + st.get("wrong_answers", 0)
                  + st.get("repeated_questions", 0) + 50 * st.get("reloads", 0))
        attack_turns = st.get("attack_turns", 0)
        has_attack_counters = "attack_turns" in st
        return {
            "win_rate": ratio(st.get("wins", 0), st.get("wins", 0) + st.get("losses", 0)),
            "se_chosen_given_available": ratio(st.get("se_chosen", 0), st.get("se_available", 0)) if has_attack_counters else nan,
            "se_available_frac": ratio(st.get("se_available", 0), attack_turns) if has_attack_counters else nan,
            "nve_immune_frac": ratio(st.get("nve_chosen", 0) + st.get("immune_chosen", 0), attack_turns) if has_attack_counters else nan,
            "faints": float(st.get("faints", nan)) if "faints" in st else nan,
            "battles": float(st.get("battles", 0)),
            "wasted_actions": float(wasted),
            "wrong_answers": float(st.get("wrong_answers", 0)),
            "menu_probes": float(st.get("menu_probes", 0)),
            "stalls": float(st.get("stalls", 0)),
        }


def load_run(run_dir: Path, tag: str) -> RunResult | None:
    """A ``bench-<tag>-...`` run dir -> ``RunResult`` (None when it is not part of the tag or has no report)."""
    match = run_id_re(tag).match(run_dir.name)
    if match is None:
        return None
    try:
        report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    milestones = {name: int(m["frame"]) for name, m in report.get("milestones", {}).items() if m.get("frame") is not None}
    firsts = report.get("firsts") or {}
    if "heal" in firsts:
        milestones["first_heal"] = int(firsts["heal"])
    return RunResult(run_id=run_dir.name, game=match["game"], cond=match["cond"], seed=int(match["seed"]),
                     frames=int(report.get("frames", 0)), milestones=milestones, stats=dict(report.get("stats", {})),
                     wall_s=float(report.get("wall_s", 0.0)), use_textbook=report.get("use_textbook"),
                     use_brain=report.get("use_brain"))


def collect_runs(runs_dir: Path, tag: str, game: str | None = None) -> list[RunResult]:
    runs = [r for d in sorted(runs_dir.glob(f"bench-{tag}-*")) if d.is_dir() and (r := load_run(d, tag)) is not None]
    return [r for r in runs if game is None or r.game == game]


# ====================================================================== report: statistics
def quantile(values: list[float], q: float) -> float:
    """Linear-interpolated quantile that stays ``inf`` when it falls on / next to a censored (inf) value."""
    if not values:
        return math.nan
    data = sorted(values)
    pos = q * (len(data) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi or data[lo] == data[hi]:
        return data[lo]
    if math.isinf(data[hi]):
        return math.inf
    return data[lo] + (data[hi] - data[lo]) * (pos - lo)


def summarize(values: list[float]) -> dict[str, float]:
    finite = [v for v in values if not math.isnan(v)]
    return {"n": len(finite), "median": quantile(finite, 0.5), "q1": quantile(finite, 0.25), "q3": quantile(finite, 0.75)}


def mann_whitney(a: list[float], b: list[float]) -> dict[str, float]:
    """Two-sided Mann-Whitney U of b against a, plus the rank-biserial effect (>0: b tends to be larger)."""
    from scipy.stats import mannwhitneyu

    a = [v for v in a if not math.isnan(v)]
    b = [v for v in b if not math.isnan(v)]
    if len(a) < 2 or len(b) < 2 or len(set(a) | set(b)) < 2:
        return {"u": math.nan, "p": math.nan, "effect": math.nan, "n_a": len(a), "n_b": len(b)}
    res = mannwhitneyu(b, a, alternative="two-sided")
    effect = 2.0 * float(res.statistic) / (len(a) * len(b)) - 1.0
    return {"u": float(res.statistic), "p": float(res.pvalue), "effect": effect, "n_a": len(a), "n_b": len(b)}


def bootstrap_median_diff(a: list[float], b: list[float], n_boot: int = 10_000, seed: int = 12345) -> tuple[float, float]:
    """95% bootstrap CI of median(b) - median(a)."""
    a_arr = np.array([v for v in a if not math.isnan(v)], dtype=float)
    b_arr = np.array([v for v in b if not math.isnan(v)], dtype=float)
    if len(a_arr) < 2 or len(b_arr) < 2:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(a_arr), size=(n_boot, len(a_arr)))
    ib = rng.integers(0, len(b_arr), size=(n_boot, len(b_arr)))
    diffs = np.median(b_arr[ib], axis=1) - np.median(a_arr[ia], axis=1)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values of a family (nan stays nan)."""
    valid = sorted(((p, k) for k, p in pvalues.items() if not math.isnan(p)))
    out = {k: math.nan for k in pvalues}
    running = 0.0
    for i, (p, k) in enumerate(valid):
        running = max(running, min(1.0, (len(valid) - i) * p))
        out[k] = running
    return out


# metric -> (label, lower_is_better).  Used for the direction of an effect.
BATTLE_METRICS = {
    "win_rate": ("tasa de victorias", False),
    "se_chosen_given_available": ("super eficaz elegido (dado disponible)", False),
    "se_available_frac": ("turnos con super eficaz disponible", None),
    "nve_immune_frac": ("poco eficaz/inmune elegido", True),
    "faints": ("debilitados propios", True),
    "battles": ("combates", None),
    "wasted_actions": ("acciones desperdiciadas", True),
    "wrong_answers": ("respuestas si/no erroneas", True),
    "menu_probes": ("sondeos de menu", True),
    "stalls": ("atascos", True),
}
PRIMARY_BATTLE = ("se_chosen_given_available", "nve_immune_frac")


def fmt_frames(value: float, budget: int) -> str:
    if math.isnan(value):
        return "-"
    return f">{budget:,}" if math.isinf(value) else f"{value:,.0f}"


def fmt_num(value: float, digits: int = 2) -> str:
    if math.isnan(value):
        return "-"
    return f"{value:.{digits}f}"


def milestone_order(runs: list[RunResult]) -> list[str]:
    names = {n for r in runs for n in r.milestones}
    frames: dict[str, list[int]] = {n: [r.milestones[n] for r in runs if n in r.milestones] for n in names}
    hint = {n: i for i, n in enumerate(MILESTONE_HINT)}
    return sorted(names, key=lambda n: (float(np.median(frames[n])), hint.get(n, 99), n))


def censored_frames(run: RunResult, name: str, budget: int) -> float:
    """Frames to a milestone; ``inf`` (censored at the budget) when not reached."""
    return float(run.milestones[name]) if name in run.milestones else math.inf


def milestone_table(group: list[RunResult], names: list[str], budget: int) -> dict[str, dict[str, Any]]:
    table = {}
    for name in names:
        values = [censored_frames(r, name, budget) for r in group]
        reached = sum(1 for v in values if not math.isinf(v))
        table[name] = {"reached": reached, "n": len(group), **summarize(values)}
    return table


def compare_pair(base: list[RunResult], treat: list[RunResult], names: list[str], budget: int) -> dict[str, Any]:
    """Mann-Whitney + bootstrap CI treat vs base for each milestone and each battle metric."""
    result: dict[str, Any] = {"milestones": {}, "metrics": {}}
    sentinel = float(budget) * 1.0 + 1.0   # censored runs rank above every reached one (ties among themselves)
    for name in names:
        a = [min(censored_frames(r, name, budget), sentinel) for r in base]
        b = [min(censored_frames(r, name, budget), sentinel) for r in treat]
        mw = mann_whitney(a, b)
        lo, hi = bootstrap_median_diff(a, b)
        mw.update({"diff_median": float(np.median(b) - np.median(a)) if a and b else math.nan, "ci_lo": lo, "ci_hi": hi,
                   "censored_at": sentinel})
        result["milestones"][name] = mw
    for metric in BATTLE_METRICS:
        a = [r.metrics()[metric] for r in base]
        b = [r.metrics()[metric] for r in treat]
        mw = mann_whitney(a, b)
        lo, hi = bootstrap_median_diff(a, b)
        fa, fb = [v for v in a if not math.isnan(v)], [v for v in b if not math.isnan(v)]
        mw.update({"diff_median": float(np.median(fb) - np.median(fa)) if fa and fb else math.nan, "ci_lo": lo, "ci_hi": hi})
        result["metrics"][metric] = mw
    return result


def primary_milestone(runs: list[RunResult], names: list[str]) -> str | None:
    """The deepest milestone reached by at least half of ALL runs of the pair (the main progress outcome)."""
    best = None
    for name in names:
        if sum(1 for r in runs if name in r.milestones) * 2 >= len(runs):
            best = name
    return best


def distinct_early(group: list[RunResult], names: list[str], k: int = 4) -> int:
    """Number of distinct opening trajectories (frames of the first ``k`` milestones): the emulator is
    deterministic and the seed only changes the agent's random choices, so identical openings are not independent."""
    return len({tuple(r.milestones.get(n) for n in names[:k]) for r in group})


def verdict(pair: str, base_n: int, treat_n: int, cmp: dict[str, Any], primary: str | None, budget: int,
            kb_info: dict[str, Any] | None, distinct: tuple[int, int] | None = None) -> tuple[str, dict[str, Any]]:
    """Plain-Spanish verdict on one (baseline, transfer) pair, plus the machine-readable decision.

    Primary family (declared beforehand, Holm-corrected): frames to the deepest milestone most runs reach,
    super-effective moves chosen when available, not-very-effective/immune moves chosen.  Everything else is
    secondary and exploratory."""
    family: dict[str, float] = {}
    if primary is not None:
        family[f"frames:{primary}"] = cmp["milestones"][primary]["p"]
    for metric in PRIMARY_BATTLE:
        family[f"metric:{metric}"] = cmp["metrics"][metric]["p"]
    adjusted = holm(family)

    def direction(key: str) -> str:
        """'better' / 'worse' / 'none' for the transfer condition on a primary outcome."""
        kind, _, name = key.partition(":")
        entry = cmp["milestones"][name] if kind == "frames" else cmp["metrics"][name]
        diff = entry["diff_median"]
        if math.isnan(diff) or diff == 0:
            return "none"
        lower_better = True if kind == "frames" else BATTLE_METRICS[name][1]
        if lower_better is None:
            return "none"
        return "better" if (diff < 0) == lower_better else "worse"

    significant = {k: direction(k) for k, p in adjusted.items() if not math.isnan(p) and p < 0.05}
    nominal = {k: direction(k) for k, p in family.items() if not math.isnan(p) and p < 0.05 and k not in significant}
    informative = None
    if kb_info is not None:
        informative = kb_info.get("types_non_neutral", 0) > 0
    labels = {f"frames:{primary}": f"frames hasta {primary}", **{f"metric:{m}": BATTLE_METRICS[m][0] for m in PRIMARY_BATTLE}}
    if significant and set(significant.values()) == {"better"}:
        outcome = "helped"
    elif significant and set(significant.values()) == {"worse"}:
        outcome = "hurt"
    elif significant:
        outcome = "mixed"
    else:
        outcome = "no_effect"
    parts = [f"Comparacion {pair} (n={base_n} vs n={treat_n} semillas, {budget:,} frames por corrida)."]
    detail = "; ".join(f"{labels[k]}: mediana {cmp_entry(cmp, k)['diff_median']:+.3g} (IC95% bootstrap "
                       f"[{cmp_entry(cmp, k)['ci_lo']:.3g}, {cmp_entry(cmp, k)['ci_hi']:.3g}], p={family[k]:.3f}, "
                       f"p Holm={adjusted[k]:.3f})" for k in family if not math.isnan(family[k]))
    if outcome == "helped":
        parts.append("La transferencia AYUDO: " + ", ".join(labels[k] for k in significant) + " mejoran de forma "
                     "estadisticamente significativa (Mann-Whitney, p corregido por Holm < 0.05).")
    elif outcome == "hurt":
        parts.append("La transferencia PERJUDICO: " + ", ".join(labels[k] for k in significant) + " empeoran de forma "
                     "estadisticamente significativa (Mann-Whitney, p corregido por Holm < 0.05).")
    elif outcome == "mixed":
        parts.append("Efecto MIXTO: hay diferencias significativas en sentidos opuestos (" +
                     ", ".join(f"{labels[k]}: {v}" for k, v in significant.items()) + ").")
    else:
        parts.append("NO se detecta un efecto significativo de la transferencia en las metricas primarias" +
                     (f" (aislado sin correccion: {', '.join(labels[k] + ' ' + v for k, v in nominal.items())})"
                      if nominal else "") + ".")
    if detail:
        parts.append("Metricas primarias: " + detail + ".")
    if informative is False:
        parts.append("Ojo: la base de conocimiento fuente no contiene ninguna evidencia de tipos distinta de 'neutral', "
                     "asi que, por construccion, no podia transferir conocimiento de tipos; lo que se mide es el "
                     "resto (menus, respuestas, curacion, exploracion).")
    secondary: dict[str, str] = {}
    for name, entry in cmp["milestones"].items():
        key = f"frames:{name}"
        if key not in family and entry["p"] < 0.05:
            secondary[f"frames hasta {name}"] = "better" if entry["diff_median"] < 0 else "worse"
    for metric, (label, lower) in BATTLE_METRICS.items():
        entry = cmp["metrics"][metric]
        if f"metric:{metric}" not in family and lower is not None and entry["p"] < 0.05:
            secondary[label] = "better" if (entry["diff_median"] < 0) == lower else "worse"
    if secondary:
        good = [k for k, v in secondary.items() if v == "better"]
        bad = [k for k, v in secondary.items() if v == "worse"]
        text = "Hallazgos exploratorios (p sin corregir < 0.05, no confirmatorios): "
        text += "a favor de la transferencia: " + ", ".join(good) if good else ""
        if bad:
            text += ("; " if good else "") + "en contra de la transferencia: " + ", ".join(bad)
        parts.append(text + ".")
    if distinct is not None and min(distinct) < min(base_n, treat_n):
        parts.append(f"Aviso: las semillas solo cambian las decisiones aleatorias del agente y el emulador es determinista; "
                     f"las corridas tienen {distinct[0]} y {distinct[1]} aperturas distintas (de {base_n} y {treat_n}), "
                     "asi que las replicas no son del todo independientes y los p-valores son optimistas.")
    parts.append(f"Con {min(base_n, treat_n)} semillas por condicion el poder estadistico es bajo: ausencia de "
                 "significancia no demuestra ausencia de efecto, y un efecto real pequeno pasaria desapercibido.")
    return " ".join(parts), {"outcome": outcome, "family_p": family, "family_p_holm": adjusted,
                             "significant": significant, "nominal": nominal, "primary_milestone": primary,
                             "secondary_p05": secondary, "distinct_early": list(distinct) if distinct else None}


def cmp_entry(cmp: dict[str, Any], key: str) -> dict[str, Any]:
    kind, _, name = key.partition(":")
    entry: dict[str, Any] = cmp["milestones"][name] if kind == "frames" else cmp["metrics"][name]
    return entry


def kb_info_of(path: Path | None) -> dict[str, Any] | None:
    """What a source KB can transfer: entries per kind, and how much type evidence is not just 'neutral'."""
    if path is None or not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    types = raw.get("types", {})
    non_neutral = 0
    for entry in types.values():
        if any(abs(float(v[1]) - 1.0) > 1e-6 for v in entry.values()):
            non_neutral += 1
    return {"path": str(path), "types": len(types), "types_non_neutral": non_neutral, "menus": len(raw.get("menus", {})),
            "dialog_words": len(raw.get("dialog", {})), "heal_events": raw.get("healing", {}).get("events", 0),
            "skills": sorted(raw.get("skills", {})), "targets": sorted(raw.get("targets", {}))}


# ====================================================================== report: assembly
def build_report(runs: list[RunResult], tag: str, game: str, budget: int | None = None,
                 source_kb: Path | None = None) -> dict[str, Any]:
    budget = budget or max((r.frames for r in runs), default=0)
    conds = sorted({r.cond for r in runs}, key=lambda c: (parse_condition(c)[0], parse_condition(c)[1] != "empty"))
    names = milestone_order(runs)
    groups = {c: [r for r in runs if r.cond == c] for c in conds}
    report: dict[str, Any] = {"tag": tag, "game": game, "budget_frames": budget, "milestone_order": names,
                              "source_kb": kb_info_of(source_kb), "conditions": {}, "pairs": {}}
    for cond, group in groups.items():
        report["conditions"][cond] = {
            "n": len(group), "seeds": sorted(r.seed for r in group),
            "incomplete": [r.run_id for r in group if r.frames < budget],
            "use_textbook": sorted({str(r.use_textbook) for r in group}), "use_brain": sorted({str(r.use_brain) for r in group}),
            "frames_run": summarize([float(r.frames) for r in group]), "distinct_early_trajectories": distinct_early(group, names),
            "milestones": milestone_table(group, names, budget),
            "metrics": {m: summarize([r.metrics()[m] for r in group]) for m in BATTLE_METRICS},
            "runs": [{"run_id": r.run_id, "seed": r.seed, "frames": r.frames, "wall_s": r.wall_s,
                      "milestones": r.milestones, "metrics": r.metrics()} for r in sorted(group, key=lambda r: r.seed)]}
    for prefix in sorted({parse_condition(c)[0] for c in conds}):
        base_c, treat_c = (f"{prefix}-empty" if prefix else "empty"), (f"{prefix}-transfer" if prefix else "transfer")
        if base_c in groups and treat_c in groups:
            pair = f"{treat_c} vs {base_c}"
            cmp = compare_pair(groups[base_c], groups[treat_c], names, budget)
            primary = primary_milestone(groups[base_c] + groups[treat_c], names)
            distinct = (distinct_early(groups[base_c], names), distinct_early(groups[treat_c], names))
            text, decision = verdict(pair, len(groups[base_c]), len(groups[treat_c]), cmp, primary, budget,
                                     report["source_kb"], distinct)
            report["pairs"][pair] = {"baseline": base_c, "treatment": treat_c, "comparison": cmp, "verdict": text,
                                     "decision": decision}
    return report


def _clean(obj: Any) -> Any:
    """JSON-safe copy: nan -> None, inf -> '>censored'."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return None
        if math.isinf(obj):
            return ">censored"
        return obj
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj


def render_markdown(report: dict[str, Any]) -> str:
    budget = report["budget_frames"]
    lines = [f"# Benchmark de transferencia `{report['tag']}` ({report['game']})", "",
             f"Presupuesto: {budget:,} frames por corrida. Hitos: mediana [Q1-Q3] de frames hasta alcanzarlo; "
             "una corrida que no lo alcanza esta censurada (cuenta como `>presupuesto`) y se informa la tasa de alcance.", ""]
    kb = report.get("source_kb")
    if kb:
        lines += [f"KB fuente `{Path(kb['path']).name}`: {kb['types']} entradas de tipos ({kb['types_non_neutral']} con "
                  f"evidencia distinta de neutral), {kb['menus']} menus, {kb['dialog_words']} palabras de dialogo, "
                  f"{kb['heal_events']} curaciones, habilidades {kb['skills']}.", ""]
    for pair, data in report["pairs"].items():
        lines += [f"## Veredicto: {pair}", "", data["verdict"], ""]
    names = report["milestone_order"]
    conds = list(report["conditions"])
    lines += ["## Frames hasta cada hito", "",
              "| hito | " + " | ".join(f"{c} (alcance, mediana [Q1-Q3])" for c in conds) + " |",
              "|---|" + "---|" * len(conds)]
    for name in names:
        cells = []
        for cond in conds:
            e = report["conditions"][cond]["milestones"][name]
            cells.append(f"{e['reached']}/{e['n']}, {fmt_frames(e['median'], budget)} "
                         f"[{fmt_frames(e['q1'], budget)}-{fmt_frames(e['q3'], budget)}]")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Metricas de combate y eficiencia (mediana [Q1-Q3] entre corridas)", "",
              "| metrica | " + " | ".join(conds) + " |", "|---|" + "---:|" * len(conds)]
    for metric, (label, _) in BATTLE_METRICS.items():
        cells = []
        for cond in conds:
            e = report["conditions"][cond]["metrics"][metric]
            digits = 3 if metric.endswith(("rate", "frac", "available")) else 1
            cells.append(f"{fmt_num(e['median'], digits)} [{fmt_num(e['q1'], digits)}-{fmt_num(e['q3'], digits)}] (n={e['n']})")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    for pair, data in report["pairs"].items():
        cmp = data["comparison"]
        lines += ["", f"## Pruebas estadisticas: {pair}", "",
                  "Mann-Whitney U bilateral (transferencia vs base); efecto = correlacion biserial de rangos (>0: la "
                  "transferencia tiende a valores mayores); IC95% bootstrap de la diferencia de medianas. Para hitos los "
                  "no alcanzados se censuran al presupuesto.", "",
                  "| variable | dif. de medianas | IC95% | U | p | efecto | n base/transf. |", "|---|---:|---|---:|---:|---:|---|"]
        rows = [(f"frames {n}", cmp["milestones"][n]) for n in names] + \
               [(BATTLE_METRICS[m][0], cmp["metrics"][m]) for m in BATTLE_METRICS]
        for label, e in rows:
            lines.append(f"| {label} | {fmt_num(e['diff_median'], 3)} | [{fmt_num(e['ci_lo'], 3)}, {fmt_num(e['ci_hi'], 3)}] | "
                         f"{fmt_num(e['u'], 1)} | {fmt_num(e['p'], 3)} | {fmt_num(e['effect'], 2)} | {e['n_a']}/{e['n_b']} |")
    lines += ["", "## Corridas", "", "| corrida | frames | wall s | hitos (frame) |", "|---|---:|---:|---|"]
    for cond, data in report["conditions"].items():
        for run in data["runs"]:
            ms = ", ".join(f"{n}={f:,}" for n, f in sorted(run["milestones"].items(), key=lambda kv: kv[1]))
            lines.append(f"| {run['run_id']} | {run['frames']:,} | {run['wall_s']:.0f} | {ms or '-'} |")
        if data["incomplete"]:
            lines.append(f"| (incompletas en {cond}: {', '.join(data['incomplete'])}) | | | |")
    return "\n".join(lines) + "\n"


def cmd_report(args: argparse.Namespace) -> int:
    runs = collect_runs(Path(args.runs_dir), args.tag, args.game)
    if not runs:
        raise SystemExit(f"no bench runs for tag {args.tag!r} in {args.runs_dir}")
    manifest: dict[str, Any] = {}
    manifest_path = Path(args.out_dir) / f"{args.tag}.manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = Path(args.source_kb or manifest.get("source_kb") or DEFAULT_SOURCE_KB)
    budget = args.frames or manifest.get("frames")
    report = build_report(runs, args.tag, args.game or runs[0].game, budget, source)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.tag}.json").write_text(json.dumps(_clean(report), indent=1, ensure_ascii=False), encoding="utf-8")
    md = render_markdown(report)
    (out_dir / f"{args.tag}.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="execute the conditions x seeds grid as parallel subprocesses")
    run.add_argument("--tag", required=True)
    run.add_argument("--game", default="cristal")
    run.add_argument("--conditions", default="notextbook-empty,notextbook-transfer",
                     help="comma list of [notextbook-|nobrain-]{empty|transfer}")
    run.add_argument("--seeds", type=int, default=5, help="number of seeds (seed0, seed0+1, ...)")
    run.add_argument("--seed0", type=int, default=1)
    run.add_argument("--seeds-list", help="explicit comma-separated seeds (overrides --seeds/--seed0)")
    run.add_argument("--frames", type=int, default=400_000)
    run.add_argument("--seconds", type=float, default=1e12, help="wall-clock cap per run (censors it like a frame cap)")
    run.add_argument("--jobs", type=int, default=6)
    run.add_argument("--source-kb", default=str(DEFAULT_SOURCE_KB))
    run.add_argument("--skip-done", action="store_true", help="skip runs that already finished with the full budget")
    run.add_argument("--dry-run", action="store_true")
    run.set_defaults(func=cmd_run)
    rep = sub.add_parser("report", help="aggregate the runs of a tag into artifacts/universal/bench/<tag>.md/.json")
    rep.add_argument("--tag", required=True)
    rep.add_argument("--game", help="restrict to one game")
    rep.add_argument("--frames", type=int, help="censoring budget (default: manifest, else the longest run)")
    rep.add_argument("--source-kb", help="source KB to describe (default: from the manifest)")
    rep.add_argument("--runs-dir", default=str(RUNS))
    rep.add_argument("--out-dir", default=str(BENCH))
    rep.set_defaults(func=cmd_report)
    args = parser.parse_args(argv)
    result: Any = args.func(args)
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
