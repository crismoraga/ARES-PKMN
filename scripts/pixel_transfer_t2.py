"""Transfer experiment for the pixel-only agent on task T2 (exploration from the end of T1).

Every T2 run of a (game, seed) starts from the same emulator state: the end of that game's x2 *empty* T1 run, replayed
from its button log. Only the input KB changes:

  own    the KB that game's empty T1 run left (interface knowledge of this game only).
  chain  that same KB merged with the KB the previous game's chain T2 run left (Rojo -> Cristal -> ... -> Negro 2,
         same seed), so exploration experience accumulates across games. The first game equals its own run.

Primary metric (declared before running): distinct tiles visited (referee). Secondary: distinct maps.

    python scripts/pixel_transfer_t2.py run --src x2 --tag t2x --seeds 0 1 2 3 4 5 6 7 8 9 --workers 12
    python scripts/pixel_transfer_t2.py report --tag t2x
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ares_u.pixel.kb import KnowledgeBase  # noqa: E402
from scripts.ares_u_bench import holm, mann_whitney, summarize  # noqa: E402

CURRICULUM = ("rojo", "cristal", "firered", "emerald", "platino", "heartgold", "negro", "negro2")
OUT = ROOT / "artifacts" / "pixel" / "transfer"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
METRICS = ("tiles", "maps")


def t1_paths(src: str, game: str, seed: int) -> tuple[Path, Path]:
    base = OUT / src / "empty" / f"{game}_s{seed}"
    return base.with_suffix(".json"), base.parent / f"{base.name}_kb.json"


def paths(tag: str, cond: str, game: str, seed: int) -> tuple[Path, Path]:
    base = OUT / tag / cond / f"{game}_s{seed}"
    return base.with_suffix(".json"), base.parent / f"{base.name}_kb.json"


def startable(src: str, game: str, seed: int) -> bool:
    res_path, kb_path = t1_paths(src, game, seed)
    if not (res_path.exists() and kb_path.exists()):
        return False
    return bool(json.loads(res_path.read_text(encoding="utf-8"))["success"])


def run_one(src: str, tag: str, cond: str, game: str, seed: int, kb_in: Path) -> dict[str, Any] | None:
    res_path, kb_path = paths(tag, cond, game, seed)
    if res_path.exists() and kb_path.exists():
        done: dict[str, Any] = json.loads(res_path.read_text(encoding="utf-8"))
        return done
    res_path.parent.mkdir(parents=True, exist_ok=True)
    t1_json, _ = t1_paths(src, game, seed)
    cmd = [PY, str(ROOT / "scripts" / "pixel_t2.py"), "--game", game, "--seed", str(seed), "--t1-json", str(t1_json),
           "--kb-in", str(kb_in), "--kb-out", str(kb_path), "--json", str(res_path)]
    log = res_path.with_suffix(".log")
    with log.open("w", encoding="utf-8") as fh:
        subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, check=False)
    if not res_path.exists():
        print(f"[fail] {cond} {game} s{seed}: see {log}", flush=True)
        return None
    res: dict[str, Any] = json.loads(res_path.read_text(encoding="utf-8"))
    m = res["metrics"]
    print(f"[done] {cond:5s} {game:9s} s{seed} tiles={m['tiles']} maps={m['maps']}", flush=True)
    return res


def chain(src: str, tag: str, seed: int, games: list[str]) -> None:
    prev: Path | None = None
    for game in games:
        if not startable(src, game, seed):
            continue  # no start state for this game/seed; the accumulated KB passes on unchanged
        own_kb = t1_paths(src, game, seed)[1]
        if prev is None:
            kb_in = own_kb
        else:
            merged = KnowledgeBase.load(own_kb).merge(KnowledgeBase.load(prev))
            kb_in = OUT / tag / "chain" / f"{game}_s{seed}_kb_in.json"
            kb_in.parent.mkdir(parents=True, exist_ok=True)
            merged.save(kb_in)
        run_one(src, tag, "chain", game, seed, kb_in)
        out_kb = paths(tag, "chain", game, seed)[1]
        if out_kb.exists():
            prev = out_kb


def cmd_run(args: argparse.Namespace) -> int:
    games = list(args.games)
    jobs = [(g, s) for s in args.seeds for g in games if startable(args.src, g, s)]
    print(f"{len(jobs)} (game, seed) pairs have a T1 start state", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, args.src, args.tag, "own", g, s, t1_paths(args.src, g, s)[1]) for g, s in jobs]
        futs += [pool.submit(chain, args.src, args.tag, s, games) for s in args.seeds]
        for f in futs:
            f.result()
    return 0


ABLATIONS = {"novalues": {"buttons", "modes", "locomotion", "patterns"}, "onlyvalues": {"values"}}


def cmd_ablate(args: argparse.Namespace) -> int:
    """Re-run the chain T2 runs with the SAME input KB files, keeping only some KB sections (isolates what part of
    the accumulated knowledge helps or hurts). The game's own T1 KB is always kept whole: only the part that came
    from the previous games is ablated."""
    jobs = []
    for kb_in in sorted((OUT / args.tag / "chain").glob("*_kb_in.json")):
        game, seed = kb_in.name[: -len("_kb_in.json")].rsplit("_s", 1)
        own = KnowledgeBase.load(t1_paths(args.src, game, int(seed))[1])
        for name in args.variants:
            out = OUT / args.tag / name / f"{game}_s{seed}_kb_in.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            # chain kb_in = own.merge(prev); rebuild it as own.merge(prev minus the ablated sections)
            prev = KnowledgeBase.load(OUT / args.tag / "chain" / f"{prev_game(game, int(seed), args.src)}_s{seed}_kb.json")
            own.merge(prev.subset(ABLATIONS[name])).save(out)
            jobs.append((name, game, int(seed), out))
    print(f"{len(jobs)} ablation runs", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for f in [pool.submit(run_one, args.src, args.tag, n, g, s, k) for n, g, s, k in jobs]:
            f.result()
    return 0


def prev_game(game: str, seed: int, src: str) -> str:
    """The game whose chain T2 KB was merged into ``game``'s chain input (the previous startable one)."""
    i = CURRICULUM.index(game)
    for g in reversed(CURRICULUM[:i]):
        if startable(src, g, seed):
            return g
    raise ValueError(f"no previous game for {game} s{seed}")


def load(tag: str, cond: str) -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for path in sorted((OUT / tag / cond).glob("*_s*.json")):
        if path.name.endswith("_kb.json") or path.name.endswith("_kb_in.json"):
            continue
        res = json.loads(path.read_text(encoding="utf-8"))
        out[(res["game"], int(res["seed"]))] = res
    return out


def cmd_report(args: argparse.Namespace) -> int:
    from scipy.stats import wilcoxon

    own, chn = load(args.tag, "own"), load(args.tag, args.cond)
    games = [g for g in CURRICULUM[1:] if any(k[0] == g for k in chn)]
    lines = [f"# Transferencia pixel-only, tarea T2 exploración ({args.tag})", "",
             "Mismo estado inicial (fin de T1 vacía); propia = KB de T1 de este juego; cadena = esa KB + la KB de "
             "exploración acumulada en los juegos anteriores. Métrica primaria: casillas distintas (árbitro).", ""]
    report: dict[str, Any] = {}
    for metric in METRICS:
        lines += [f"## {metric}", "", "| juego | n | mediana propia | mediana cadena | cadena mejor | peor | p MW | p Holm |",
                  "|---|---|---|---|---|---|---|---|"]
        pvals: dict[str, float] = {}
        rows: dict[str, Any] = {}
        diffs: list[float] = []
        for game in games:
            seeds = sorted(s for (g, s) in chn if g == game and (g, s) in own)
            a = [float(own[(game, s)]["metrics"][metric]) for s in seeds]
            b = [float(chn[(game, s)]["metrics"][metric]) for s in seeds]
            if not seeds:
                continue
            pvals[game] = mann_whitney(a, b)["p"]
            diffs += [math.log((y + 1) / (x + 1)) for x, y in zip(a, b)]
            rows[game] = {"n": len(seeds), "own": summarize(a)["median"], "chain": summarize(b)["median"],
                          "better": sum(y > x for x, y in zip(a, b)), "worse": sum(y < x for x, y in zip(a, b))}
        adj = holm(pvals)
        for game, r in rows.items():
            lines.append(f"| {game} | {r['n']} | {r['own']:.0f} | {r['chain']:.0f} | {r['better']} | {r['worse']} | "
                         f"{pvals[game]:.3f} | {adj[game]:.3f} |")
        nz = [d for d in diffs if d != 0.0]
        p = float(wilcoxon(nz).pvalue) if len(nz) >= 6 else math.nan
        ratio = math.exp(sorted(diffs)[len(diffs) // 2]) if diffs else math.nan
        report[metric] = {"per_game": rows, "pairs": len(diffs), "better": sum(d > 0 for d in diffs),
                          "worse": sum(d < 0 for d in diffs), "median_ratio": ratio, "wilcoxon_p": p}
        lines += ["", f"Global (n={len(diffs)} pares, sin Rojo que es igual en ambas): cadena mejor en "
                  f"{report[metric]['better']}, peor en {report[metric]['worse']}; razón mediana (x+1) {ratio:.2f}; "
                  f"Wilcoxon p={p:.3f}.", ""]
    folder = OUT / args.tag
    suffix = "" if args.cond == "chain" else f"_{args.cond}"
    (folder / f"report{suffix}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    text = "\n".join(lines) + "\n"
    (folder / f"report{suffix}.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--src", default="x2", help="T1 transfer tag whose empty runs define the start states")
    r.add_argument("--tag", required=True)
    r.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    r.add_argument("--games", nargs="+", default=list(CURRICULUM))
    r.add_argument("--workers", type=int, default=12)
    p = sub.add_parser("report")
    p.add_argument("--tag", required=True)
    p.add_argument("--cond", default="chain", help="condition compared against 'own' (chain or an ablation)")
    a = sub.add_parser("ablate")
    a.add_argument("--src", default="x2")
    a.add_argument("--tag", required=True)
    a.add_argument("--variants", nargs="+", default=list(ABLATIONS))
    a.add_argument("--workers", type=int, default=14)
    args = ap.parse_args(argv)
    return {"run": cmd_run, "report": cmd_report, "ablate": cmd_ablate}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
