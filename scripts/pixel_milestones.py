"""Milestone ladder benchmark (cross-cutting, identical for every game): how far does each agent get from power-on?

Declared before running (this file is committed before the first run):
  Milestones, all scored by the RAM referee only after M1 (boot RAM is garbage) and only where the field is verified
  for that game (otherwise "no medible", never guessed):
    M1 mundo            first steps in the world (T1 rule: 2 referee-seen 1-2 tile steps on one map)
    M2 sale_del_mapa    a second distinct map after M1 (leaves the starting room/house)
    M3 primer_pokemon   party_count >= 1
    M4 primer_combate   first valid in_battle
    M5 segundo_pokemon  party_count >= 2 (capture or gift)
    M6 primera_medalla  badges >= 1 (first gym leader beaten)
  Agents (same power-on start, same seed, same frame budget, same press timing, same emulator and referee):
    random  uniform random buttons (+ a random touch cell on DS), the floor baseline
    empty   pixel agent 0.3 with an empty KB
    chain   pixel agent 0.3 with the KB the x2 chain had accumulated on the previous games (never this game)
  Budget: GB/GBC/GBA 150k frames (~42 min of play), NDS 80k. Seeds 0-4.
  Primary comparisons: per milestone, reached k/n and frames to reach it (failure = budget + 1);
    empty vs random and chain vs empty, Mann-Whitney per milestone pooled over games (pairs game x seed, Wilcoxon).

    .venv/Scripts/python.exe scripts/pixel_milestones.py run --workers 15
    .venv/Scripts/python.exe scripts/pixel_milestones.py report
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CURRICULUM = ("rojo", "cristal", "firered", "emerald", "platino", "heartgold", "negro", "negro2")
BUDGET = {"gb": 150_000, "gbc": 150_000, "gba": 150_000, "nds": 80_000}
MILESTONES = (("M1", "mundo", None), ("M2", "sale_del_mapa", "map_id"), ("M3", "primer_pokemon", "party_count"),
              ("M4", "primer_combate", "in_battle"), ("M5", "segundo_pokemon", "party_count"),
              ("M6", "primera_medalla", "badges"))
LABEL = {"mundo": "en el mundo", "sale_del_mapa": "sale del primer mapa", "primer_pokemon": "primer Pokémon",
         "primer_combate": "primer combate", "segundo_pokemon": "segundo Pokémon", "primera_medalla": "primera medalla"}
AGENTS = ("random", "empty", "chain")
OUT = ROOT / "artifacts" / "pixel" / "milestones"
X2 = ROOT / "artifacts" / "pixel" / "transfer" / "x2"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")


def chain_kb(game: str, seed: int) -> Path | None:
    i = CURRICULUM.index(game)
    if i == 0:
        return None
    path = X2 / ("empty" if i == 1 else "chain") / f"{CURRICULUM[i - 1]}_s{seed}_kb.json"
    return path if path.exists() else None


class RandomAgent:
    """Floor baseline: uniform over the console's buttons and WAIT (and one random touch cell on DS)."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.n_steps = 0

    def step(self, view: Any) -> None:
        from ares_u.pixel.agent import DIRS, HOLD, RELEASE_DIR, RELEASE_OTHER, WAIT_FRAMES

        pool = list(view.buttons) + ["WAIT"] + (["TOUCH"] if getattr(view, "can_touch", False) else [])
        pick = pool[int(self.rng.integers(len(pool)))]
        if pick == "WAIT":
            view.wait(WAIT_FRAMES)
        elif pick == "TOUCH":
            r, c = int(self.rng.integers(3)), int(self.rng.integers(3))  # bottom screen is 256 x 192
            view.touch(int((c + 0.5) * 256 / 3), int((r + 0.5) * 192 / 3), HOLD, RELEASE_OTHER)
        else:
            view.press(frozenset({pick}), HOLD, RELEASE_DIR if pick in DIRS else RELEASE_OTHER)
        self.n_steps += 1


def cmd_episode(args: argparse.Namespace) -> int:
    from ares_u.pixel.agent import AGENT_VERSION, PixelAgent
    from ares_u.pixel.env import PixelEnv, referee_handle
    from ares_u.pixel.kb import KnowledgeBase
    from ares_u.pixel.record import manifest_from_env
    from ares_u.pixel.tasks import AgentView
    from scripts.pixel_demo import Race

    env = PixelEnv(args.game, seed=args.seed)
    kb_games: list[str] = []
    try:
        view = AgentView(env)
        agent: Any
        if args.agent == "random":
            agent = RandomAgent(args.seed)
        else:
            kb = KnowledgeBase.empty() if args.kb == "none" else KnowledgeBase.load(args.kb)
            kb_games = list(dict.fromkeys(str(p["game"]) for p in kb.provenance))
            agent = PixelAgent(kb, env.console, args.seed, learn=True, transfer="bounded")
        race = Race(args.game)
        budget = BUDGET[env.console]
        reached: dict[str, int | None] = {name: None for _, name, _ in MILESTONES}
        unverified: set[str] = set()
        maps_after: set[tuple[int, ...]] = set()
        maps_all: set[tuple[int, ...]] = set()
        tiles: set[tuple[tuple[int, ...], int, int]] = set()
        battles = 0
        prev_battle = False
        while env.frame_count < budget:
            agent.step(view)
            race.poll(env)
            try:
                snap = race.referee.snapshot(referee_handle(env))
            except Exception:
                continue
            if not snap.valid:
                continue
            unverified.update(snap.unverified)
            if race.success_at is not None and reached["mundo"] is None:
                reached["mundo"] = race.success_at
            if reached["mundo"] is None:
                continue
            f = env.frame_count
            mid = tuple(int(v) for v in snap.map_id)
            if not snap.in_battle:
                maps_all.add(mid)
                tiles.add((mid, int(snap.x), int(snap.y)))
                maps_after.add(mid)
                if len(maps_after) >= 2 and reached["sale_del_mapa"] is None:
                    reached["sale_del_mapa"] = f
            if snap.in_battle and not prev_battle:
                battles += 1
                if reached["primer_combate"] is None:
                    reached["primer_combate"] = f
            prev_battle = bool(snap.in_battle)
            if 1 <= snap.party_count <= 6:
                if reached["primer_pokemon"] is None:
                    reached["primer_pokemon"] = f
                if snap.party_count >= 2 and reached["segundo_pokemon"] is None:
                    reached["segundo_pokemon"] = f
            if 1 <= snap.badges <= 16 and reached["primera_medalla"] is None:
                reached["primera_medalla"] = f
        measurable = {name: (field is None or field not in unverified) for _, name, field in MILESTONES}
        manifest = manifest_from_env(env, AGENT_VERSION)
        res = {"game": args.game, "seed": args.seed, "agent": args.agent, "kb_games": kb_games, "budget": budget,
               "reached": reached, "measurable": measurable, "unverified": sorted(unverified), "tiles": len(tiles),
               "maps": len(maps_all), "battles": battles, "frames": env.frame_count, "steps": agent.n_steps,
               "manifest": manifest}
    finally:
        env.close()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("game", "seed", "agent", "reached", "tiles", "maps")}), flush=True)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    jobs = []
    for seed in args.seeds:
        for game in args.games:
            for agent in args.agents:
                if agent == "chain" and chain_kb(game, seed) is None:
                    continue
                jobs.append((game, seed, agent))
    # longest first (NDS and GBA), so the pool drains evenly
    jobs.sort(key=lambda j: (j[0] not in ("platino", "heartgold", "negro", "negro2", "firered", "emerald"), j[1]))

    def one(job: tuple[str, int, str]) -> None:
        game, seed, agent = job
        out = OUT / agent / f"{game}_s{seed}.json"
        if out.exists():
            return
        kb = chain_kb(game, seed) if agent == "chain" else None
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.with_suffix(".log").open("w", encoding="utf-8") as fh:
            subprocess.run([PY, str(Path(__file__)), "episode", "--game", game, "--seed", str(seed), "--agent", agent,
                            "--kb", str(kb) if kb else "none", "--out", str(out)], cwd=ROOT, stdout=fh,
                           stderr=subprocess.STDOUT, check=False)
        print(f"[{'done' if out.exists() else 'FAIL'}] {agent:6s} {game:9s} s{seed}", flush=True)

    print(f"{len(jobs)} episodes", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, jobs))
    return 0


def load(agent: str) -> dict[tuple[str, int], dict[str, Any]]:
    out = {}
    for path in sorted((OUT / agent).glob("*_s*.json")):
        res = json.loads(path.read_text(encoding="utf-8"))
        out[(res["game"], int(res["seed"]))] = res
    return out


def frames_to(res: dict[str, Any], name: str) -> float:
    v = res["reached"][name]
    return float(v) if v is not None else float(res["budget"] + 1)


def cmd_report(args: argparse.Namespace) -> int:
    from scipy.stats import wilcoxon

    data = {a: load(a) for a in AGENTS}
    lines = ["# Escalera de hitos (transversal, igual para todo juego)", "",
             "Desde el encendido, mismo presupuesto (GB/GBC/GBA 150k fotogramas, NDS 80k), mismas semillas, mismo "
             "árbitro. Celda: alcanzado k/n y mediana de fotogramas entre los que lo alcanzan. n/m = no medible "
             "(campo no verificado en ese juego).", ""]
    report: dict[str, Any] = {"per_game": {}, "pooled": {}}
    header = "| juego | agente | " + " | ".join(f"{m} {LABEL[n]}" for m, n, _ in MILESTONES) + " | casillas | mapas |"
    lines += [header, "|" + "---|" * (len(MILESTONES) + 4)]
    for game in CURRICULUM:
        for agent in AGENTS:
            runs = [r for (g, _), r in data[agent].items() if g == game]
            if not runs:
                continue
            cells = []
            for _, name, _ in MILESTONES:
                if not all(r["measurable"][name] for r in runs):
                    cells.append("n/m")
                    continue
                hit = [r["reached"][name] for r in runs if r["reached"][name] is not None]
                cells.append(f"{len(hit)}/{len(runs)}" + (f" ({int(np.median(hit)):,})" if hit else ""))
                report["per_game"].setdefault(game, {}).setdefault(agent, {})[name] = [len(hit), len(runs)]
            lines.append(f"| {game} | {agent} | " + " | ".join(cells) +
                         f" | {int(np.median([r['tiles'] for r in runs]))} | {int(np.median([r['maps'] for r in runs]))} |")
    lines += ["", "## Comparaciones agrupadas (pares juego×semilla, solo hitos medibles)", "",
              "| hito | comparación | alcanzado A | alcanzado B | B más rápido | B más lento | razón mediana | Wilcoxon p |",
              "|---|---|---|---|---|---|---|---|"]
    for _, name, _ in MILESTONES:
        for a, b in (("random", "empty"), ("empty", "chain")):
            keys = [k for k in data[b] if k in data[a] and data[a][k]["measurable"][name] and data[b][k]["measurable"][name]]
            if not keys:
                continue
            logs = [math.log(frames_to(data[b][k], name) / frames_to(data[a][k], name)) for k in keys]
            nz = [d for d in logs if d != 0.0]
            p = float(wilcoxon(nz).pvalue) if len(nz) >= 6 else math.nan
            ha = sum(data[a][k]["reached"][name] is not None for k in keys)
            hb = sum(data[b][k]["reached"][name] is not None for k in keys)
            ratio = math.exp(float(np.median(logs)))
            report["pooled"][f"{name}|{a}|{b}"] = {"n": len(keys), "a": ha, "b": hb, "faster": sum(d < 0 for d in logs),
                                                    "slower": sum(d > 0 for d in logs), "ratio": ratio, "p": p}
            lines.append(f"| {name} | {a} → {b} | {ha}/{len(keys)} | {hb}/{len(keys)} | {sum(d < 0 for d in logs)} | "
                         f"{sum(d > 0 for d in logs)} | {ratio:.2f} | {p:.3g} |")
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    text = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("episode")
    e.add_argument("--game", required=True)
    e.add_argument("--seed", type=int, required=True)
    e.add_argument("--agent", required=True, choices=AGENTS)
    e.add_argument("--kb", default="none")
    e.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    r.add_argument("--games", nargs="+", default=list(CURRICULUM))
    r.add_argument("--agents", nargs="+", default=list(AGENTS))
    r.add_argument("--workers", type=int, default=15)
    sub.add_parser("report")
    args = ap.parse_args(argv)
    return {"episode": cmd_episode, "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
