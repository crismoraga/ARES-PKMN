"""Transfer experiment for the pixel-only agent on task T1 (power-on -> first steps on the overworld).

Conditions (same seeds, same frame budget per platform, KB always learning inside the run):
  empty  every game starts from an empty KB.
  loo    leave-one-out: the KB is the merge of the KBs the *empty* runs of all OTHER games produced (same seed).
  chain  curriculum Rojo -> Cristal -> FireRed -> Emerald -> Platino -> HeartGold -> Negro -> Negro2: each game starts
         from the KB the previous game in the chain left (same seed). The first game equals its empty run.

    python scripts/pixel_transfer.py run --tag x1 --seeds 0 1 2 3 4 --workers 6
    python scripts/pixel_transfer.py report --tag x1

Every run is a subprocess of scripts/pixel_t1.py, so each emulator lives in its own process and each result JSON
carries a replayable manifest (ROM sha256 + button log) and the input/output KB sha256.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ares_u.pixel.kb import KnowledgeBase  # noqa: E402
from scripts.ares_u_bench import holm, mann_whitney, summarize  # noqa: E402

CURRICULUM = ("rojo", "cristal", "firered", "emerald", "platino", "heartgold", "negro", "negro2")
PLATFORM = {"rojo": "gb", "cristal": "gb", "firered": "gba", "emerald": "gba", "platino": "nds", "heartgold": "nds",
            "negro": "nds", "negro2": "nds"}
BUDGET = {"gb": 60_000, "gba": 60_000, "nds": 40_000}
OUT = ROOT / "artifacts" / "pixel" / "transfer"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
TRANSFER = "bounded"  # how a run uses its input KB (ares_u.pixel.agent.TRANSFER_POLICIES); set by --transfer


def run_dir(tag: str) -> Path:
    return OUT / tag


def paths(tag: str, cond: str, game: str, seed: int) -> tuple[Path, Path]:
    base = run_dir(tag) / cond / f"{game}_s{seed}"
    return base.with_suffix(".json"), base.parent / f"{base.name}_kb.json"


def run_one(tag: str, cond: str, game: str, seed: int, kb_in: Path | None) -> dict[str, Any] | None:
    res_path, kb_path = paths(tag, cond, game, seed)
    if res_path.exists() and kb_path.exists():
        done: dict[str, Any] = json.loads(res_path.read_text(encoding="utf-8"))
        return done
    res_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(ROOT / "scripts" / "pixel_t1.py"), "--game", game, "--seed", str(seed),
           "--kb-in", str(kb_in) if kb_in else "none", "--kb-out", str(kb_path),
           "--max-frames", str(BUDGET[PLATFORM[game]]), "--json", str(res_path), "--transfer", TRANSFER]
    log = res_path.with_suffix(".log")
    with log.open("w", encoding="utf-8") as fh:
        subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, check=False)
    if not res_path.exists():
        print(f"[fail] {cond} {game} s{seed}: see {log}", flush=True)
        return None
    res: dict[str, Any] = json.loads(res_path.read_text(encoding="utf-8"))
    print(f"[done] {cond:5s} {game:9s} s{seed} success={res['success']} frames={res['frames_to_success']}", flush=True)
    return res


def loo_kb(tag: str, game: str, seed: int, games: Iterable[str]) -> Path:
    """Merge of the empty-condition KBs of every other game (fixed curriculum order, so the merge is reproducible)."""
    merged = KnowledgeBase.empty()
    for other in games:
        if other == game:
            continue
        _, kb_path = paths(tag, "empty", other, seed)
        if kb_path.exists():
            merged = merged.merge(KnowledgeBase.load(kb_path))
    out = run_dir(tag) / "loo" / f"{game}_s{seed}_kb_in.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.save(out)
    return out


def chain(tag: str, seed: int, games: list[str]) -> None:
    prev_kb: Path | None = paths(tag, "empty", games[0], seed)[1]
    for game in games[1:]:
        run_one(tag, "chain", game, seed, prev_kb)
        prev_kb = paths(tag, "chain", game, seed)[1]
        if not prev_kb.exists():
            return


def lap2(tag: str, seed: int, games: list[str]) -> None:
    """Second lap of the curriculum: starts from the KB the first chain left after its last game."""
    prev_kb = paths(tag, "chain", games[-1], seed)[1]
    if not prev_kb.exists():
        return
    for game in games:
        run_one(tag, "lap2", game, seed, prev_kb)
        prev_kb = paths(tag, "lap2", game, seed)[1]
        if not prev_kb.exists():
            return


def cmd_run(args: argparse.Namespace) -> int:
    global TRANSFER
    TRANSFER = args.transfer
    games = list(args.games)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        if "empty" in args.conditions:
            list(pool.map(lambda gs: run_one(args.tag, "empty", gs[0], gs[1], None),
                          [(g, s) for s in args.seeds for g in games]))
        if "loo" in args.conditions:
            list(pool.map(lambda gs: run_one(args.tag, "loo", gs[0], gs[1], loo_kb(args.tag, gs[0], gs[1], games)),
                          [(g, s) for s in args.seeds for g in games]))
        if "chain" in args.conditions:
            list(pool.map(lambda s: chain(args.tag, s, games), args.seeds))
        if "lap2" in args.conditions:
            list(pool.map(lambda s: lap2(args.tag, s, games), args.seeds))
    return 0


# ---------------------------------------------------------------- report

def load(tag: str, cond: str) -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = {}
    folder = run_dir(tag) / cond
    for path in sorted(folder.glob("*_s*.json")):
        if path.name.endswith("_kb.json") or path.name.endswith("_kb_in.json"):
            continue
        res = json.loads(path.read_text(encoding="utf-8"))
        out[(res["game"], int(res["seed"]))] = res
    return out


def censored(res: dict[str, Any]) -> float:
    """Frames to success; a failure ranks after every success (budget + 1)."""
    if res["success"]:
        return float(res["frames_to_success"])
    return float(BUDGET[PLATFORM[res["game"]]] + 1)


def wasted(res: dict[str, Any]) -> float:
    counts = res.get("outcome_counts") or {}
    total = nothing = 0
    for ctx in counts.values():
        for outcome, n in ctx.items():
            total += n
            nothing += n if outcome == "nothing" else 0
    return nothing / total if total else math.nan


def compare(base: dict[tuple[str, int], dict[str, Any]], treat: dict[tuple[str, int], dict[str, Any]],
            games: list[str]) -> dict[str, Any]:
    per_game: dict[str, Any] = {}
    pvals: dict[str, float] = {}
    pairs: list[float] = []
    for game in games:
        seeds = sorted(s for (g, s) in treat if g == game and (g, s) in base)
        if not seeds:
            continue
        a = [censored(base[(game, s)]) for s in seeds]
        b = [censored(treat[(game, s)]) for s in seeds]
        mw = mann_whitney(a, b)
        pvals[game] = mw["p"]
        pairs += [math.log(y / x) for x, y in zip(a, b)]
        per_game[game] = {
            "n": len(seeds), "base": summarize(a), "treat": summarize(b),
            "base_success": sum(base[(game, s)]["success"] for s in seeds),
            "treat_success": sum(treat[(game, s)]["success"] for s in seeds),
            "base_wasted": summarize([wasted(base[(game, s)]) for s in seeds])["median"],
            "treat_wasted": summarize([wasted(treat[(game, s)]) for s in seeds])["median"],
            "mw_p": mw["p"], "effect": mw["effect"], "faster_seeds": sum(y < x for x, y in zip(a, b)),
        }
    adj = holm(pvals)
    for game, p in adj.items():
        per_game[game]["holm_p"] = p
    overall: dict[str, Any] = {"pairs": len(pairs)}
    if len(pairs) >= 6:
        from scipy.stats import wilcoxon

        nz = [p for p in pairs if p != 0.0]
        overall["wilcoxon_p"] = float(wilcoxon(nz).pvalue) if len(nz) >= 6 else math.nan
        overall["median_ratio"] = math.exp(sorted(pairs)[len(pairs) // 2])
        overall["faster"] = sum(p < 0 for p in pairs)
        overall["slower"] = sum(p > 0 for p in pairs)
    return {"per_game": per_game, "overall": overall}


def fmt(v: float) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3f}"


def render(tag: str, report: dict[str, Any]) -> str:
    lines = [f"# Transferencia pixel-only, tarea T1 ({tag})", "",
             "Fotogramas desde el encendido hasta los primeros pasos en el mundo (árbitro RAM). Fallo = presupuesto+1.",
             f"Presupuesto: GB/GBA {BUDGET['gb']:,}, NDS {BUDGET['nds']:,} fotogramas.", ""]
    for name, cmp in report.items():
        lines += [f"## vacía vs {name}", "",
                  "| juego | n | éxito vacía | éxito " + name + " | mediana vacía | mediana " + name
                  + " | más rápido | % nada vacía | % nada " + name + " | p MW | p Holm |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for game, g in cmp["per_game"].items():
            lines.append(f"| {game} | {g['n']} | {g['base_success']}/{g['n']} | {g['treat_success']}/{g['n']} | "
                         f"{fmt(g['base']['median'])} | {fmt(g['treat']['median'])} | {g['faster_seeds']}/{g['n']} | "
                         f"{fmt(g['base_wasted'])} | {fmt(g['treat_wasted'])} | {fmt(g['mw_p'])} | {fmt(g['holm_p'])} |")
        o = cmp["overall"]
        if "wilcoxon_p" in o:
            lines += ["", f"Global (pares juego×semilla, n={o['pairs']}): más rápido en {o['faster']}, más lento en "
                      f"{o['slower']}; razón mediana de fotogramas {o['median_ratio']:.2f}; Wilcoxon p={fmt(o['wilcoxon_p'])}.",
                      ""]
    return "\n".join(lines) + "\n"


def cmd_report(args: argparse.Namespace) -> int:
    games = list(args.games)
    empty = load(args.tag, "empty")
    report: dict[str, Any] = {}
    for cond in ("loo", "chain", "lap2"):
        treat = load(args.tag, cond)
        if treat:
            report[cond] = compare(empty, treat, games)
    lap1, lap2_res = load(args.tag, "chain"), load(args.tag, "lap2")
    if lap1 and lap2_res:
        report["lap2_vs_chain"] = compare(lap1, lap2_res, games)
    folder = run_dir(args.tag)
    (folder / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    text = render(args.tag, report)
    (folder / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    r.add_argument("--games", nargs="+", default=list(CURRICULUM))
    r.add_argument("--conditions", nargs="+", default=["empty", "loo", "chain"])
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--transfer", default="bounded", help="naive|family|bounded|family_bounded")
    p = sub.add_parser("report")
    p.add_argument("--tag", required=True)
    p.add_argument("--games", nargs="+", default=list(CURRICULUM))
    args = ap.parse_args(argv)
    return cmd_run(args) if args.cmd == "run" else cmd_report(args)


if __name__ == "__main__":
    raise SystemExit(main())
