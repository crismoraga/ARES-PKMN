"""T3 -- battle and capture from a checkpoint where the first Pokemon is already in the party (no intro, no naming).

Declared before running (committed before the first run):
  Start: one fixed savestate per game (party >= 1, most of them inside a wild battle), loaded into the pixel
  environment; the episode then runs for a fixed frame budget (GB/GBC 24k, GBA 24k, NDS 16k frames).
  Agents (same checkpoint, seed, budget, press timing, referee):
    random   uniform random buttons (floor baseline)
    mash_a   classic heuristic: A whenever the screen is a battle/menu/text, a random direction otherwise
    ppo      the E4 PPO pixel policy (CNN, trained on Rojo -> Cristal -> Esmeralda -> Platino -> Negro for exploration),
             run as is (stochastic, same 9 buttons, 24-frame action repeat): the "train a network with RL" practice
    empty    pixel agent 0.4 with the HP-gauge battle reward, empty KB
    chain    the same agent with the KB its T3 runs left on the previous games of the curriculum (same seed)
  Measurement (never seen by the agents): the referee reads RAM for battles entered, captures (party grows),
  black-outs (party HP 0) and final party HP; a battle is WON when the opponent's HP gauge (top gauge, pixel
  vision of the scorer) reaches empty before the battle ends. Win rate = won / battles finished.
  PRIMARY (fixed before the full run; the pixel gauge win detector failed on FireRed in the smoke test, so it is
  only secondary):
    CP-B (trainer/rival battle, cannot be fled): win rate of the checkpoint battle (won = it ended without a
         black-out) and frames until it is decided.
    CP-A (wild battle + free play): battles survived (ended without black-out) per episode, captures, black-outs.
    Elo of the five agents from per-episode duels on the same checkpoint and seed (primary score above).
  Comparisons: chain vs empty, empty vs mash_a, empty vs ppo, chain vs ppo (Wilcoxon / exact sign tests).

    .venv/Scripts/python.exe scripts/pixel_t3.py run --seeds 0 1 2 3 4 5 6 7 8 9 --workers 15
    .venv/Scripts/python.exe scripts/pixel_t3.py report
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ares_u.pixel.env import PixelEnv  # noqa: E402

STATES = ROOT / "artifacts" / "pixel" / "referee_states"
# checkpoint id -> (game, savestate). CP-A: wild battle (then free play in the grass); CP-B: trainer/rival battle
# (cannot be fled: won or lost, the closest available stand-in for a gym leader). Curriculum order.
CHECKPOINTS = {"rojo_A": ("rojo", "rojo_wild_battle_1badge.state"), "rojo_B": ("rojo", "rojo_rival_battle.state"),
               "cristal_A": ("cristal", "cristal_wild_battle.state"),
               "cristal_B": ("cristal", "cristal_trainer_battle_1badge.state"),
               "firered_A": ("firered", "firered_wild_battle_4badges.state"),
               "firered_B": ("firered", "firered_trainer_battle_3badges.state"),
               "emerald_A": ("emerald", "emerald_wild_battle_1badge.state"),
               "platino_A": ("platino", "platino_wild_battle.state"),
               "negro_B": ("negro", "negro_rival_battle_menu.state")}
ORDER = tuple(CHECKPOINTS)
BUDGET = {"gb": 24_000, "gbc": 24_000, "gba": 24_000, "nds": 16_000}
AGENTS = ("random", "mash_a", "ppo", "empty", "chain", "ppo_ft", "ppo_ft2")
# ppo_ft: the E4 CNN fine-tuned for battle with PPO from pixels (scripts/pixel_battle_ppo.py), trained ONLY on
# rojo_A rojo_B cristal_A cristal_B firered_A firered_B; emerald_A platino_A negro_B are held out. Declared before
# evaluating: primary = paired score ppo -> ppo_ft on the held-out checkpoints, and on the training ones.
PPO_FT_POLICY = ROOT / "artifacts" / "pixel" / "battle_ppo" / "final.pt"
# ppo_ft2: round 2 from ppo_ft with the audited reward (truncation bootstrap, no time penalty, symmetric HP, own-faint
# penalty) and emerald_A added to training; held out: platino_A, negro_B (both DS). Declared before evaluating:
# primary = paired score ppo_ft -> ppo_ft2 and ppo -> ppo_ft2 on platino_A + negro_B.
PPO_FT2_POLICY = ROOT / "artifacts" / "pixel" / "battle_ppo2" / "final.pt"
PPO_POLICY = ROOT / "artifacts" / "ares_u" / "e4" / "finetune" / "seed{k}" / "stage4_negro" / "final.pt"
OUT = ROOT / "artifacts" / "pixel" / os.environ.get("ARES_T3_TAG", "t3")  # t3 = agent 0.4, t3v05 = 0.5
GOAL_ONLY = os.environ.get("ARES_T3_TAG", "t3") != "t3"  # 0.5: damage-only reward inside battles
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
NATIVE_GBA = ("firered", "emerald")  # their checkpoints were made with the single-console mGBA shim


class CheckpointEnv(PixelEnv):
    """PixelEnv whose FireRed/Emerald core is the native shim that produced their savestates."""

    def _make_bridge(self) -> Any:
        if self.game_key in NATIVE_GBA:
            from ares_u.nav.env import DEFAULT_DLL, DEFAULT_ROMS
            from core.bridge.ffi_mgba import NativeLibMGBABridge

            self.rtc_pinned = False
            return NativeLibMGBABridge(DEFAULT_DLL, DEFAULT_ROMS[self.game_key], is_emerald=self.game_key == "emerald")
        return super()._make_bridge()

    def power_on(self) -> None:
        if self.game_key not in NATIVE_GBA:
            super().power_on()
            return
        from ares_u.pixel.env import Screen

        self.close()
        self._bridge = self._make_bridge()
        self.log, self.frame_count, self.replayable = [], 0, True
        self.native_size = (160, 240)
        self.screens = (Screen("main", 0, 160),)


def start(cp: str, seed: int) -> tuple[CheckpointEnv, str]:
    game, name = CHECKPOINTS[cp]
    env = CheckpointEnv(game, seed=seed)
    state = (STATES / name).read_bytes()
    env.load_state(state)
    env.frame_count = 0
    env.log = []
    return env, hashlib.sha1(state).hexdigest()


class RandomAgent:
    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.n_steps = 0

    def step(self, view: Any) -> None:
        from ares_u.pixel.agent import DIRS, HOLD, RELEASE_DIR, RELEASE_OTHER, WAIT_FRAMES

        pool = list(view.buttons) + ["WAIT"]
        pick = pool[int(self.rng.integers(len(pool)))]
        if pick == "WAIT":
            view.wait(WAIT_FRAMES)
        else:
            view.press(frozenset({pick}), HOLD, RELEASE_DIR if pick in DIRS else RELEASE_OTHER)
        self.n_steps += 1


class MashA(RandomAgent):
    """A on battle/menu/text screens (pixel context), a random walk otherwise."""

    def step(self, view: Any) -> None:
        from ares_u.pixel.agent import DIRS, HOLD, RELEASE_DIR, RELEASE_OTHER, perceive

        raw = perceive(view.observe()).raw
        if raw in ("battle", "battle_menu", "menu", "text"):
            view.press(frozenset({"A"}), HOLD, RELEASE_OTHER)
        else:
            d = DIRS[int(self.rng.integers(4))]
            view.press(frozenset({d}), HOLD, RELEASE_DIR)
        self.n_steps += 1


class PPOAgent(RandomAgent):
    """E4 PPO policy: grayscale 84x84 stack of 4 (top screen on DS), 9 universal actions, 24-frame repeat."""

    def __init__(self, seed: int, policy: Path | None = None) -> None:
        super().__init__(seed)
        import torch

        from ares_u.nav.env import FramePreprocessor, NavConfig
        from ares_u.nav.train import load_policy

        torch.set_num_threads(1)
        self.torch = torch
        path = policy if policy is not None else Path(str(PPO_POLICY).format(k=seed % 3))
        self.model = load_policy(path, NavConfig("emerald")).eval()
        self.pre = FramePreprocessor(84, 84)
        self.stack: list[Any] = []
        self.gen = torch.Generator().manual_seed(seed)

    def step(self, view: Any) -> None:
        from ares_u.nav.env import ACTION_NAMES

        rgb = view.observe()
        if rgb.shape[0] > 300:  # DS: top screen, as in E3/E4
            rgb = rgb[:192]
        packed = (rgb[..., 0].astype(np.uint32) | (rgb[..., 1].astype(np.uint32) << 8)
                  | (rgb[..., 2].astype(np.uint32) << 16))
        frame = self.pre(packed)
        self.stack = (self.stack + [frame])[-4:]
        while len(self.stack) < 4:
            self.stack.insert(0, frame)
        x = self.torch.from_numpy(np.stack(self.stack)[None]).float().div_(255.0)
        with self.torch.no_grad():
            logits, _ = self.model(x)
        a = int(self.torch.multinomial(self.torch.softmax(logits[0], -1), 1, generator=self.gen).item())
        name = ACTION_NAMES[a]
        if name == "NOOP":
            view.wait(24)
        else:
            view.press(frozenset({name}), 6, 18)
        self.n_steps += 1


def chain_kb(game: str, seed: int) -> Path | None:
    i = ORDER.index(game)
    if i == 0:
        return None
    path = OUT / "chain" / f"{ORDER[i - 1]}_s{seed}_kb.json"
    return path if path.exists() else None


def cmd_episode(args: argparse.Namespace) -> int:
    from ares_u.pixel.agent import AGENT_VERSION, PixelAgent
    from ares_u.pixel.env import referee_handle
    from ares_u.pixel.kb import KnowledgeBase
    from ares_u.pixel.referee import referee_for
    from ares_u.pixel.tasks import AgentView

    env, state_sha = start(args.game, args.seed)
    kb = KnowledgeBase.empty() if args.kb == "none" else KnowledgeBase.load(args.kb)
    try:
        view = AgentView(env)
        agent: Any
        if args.agent == "random":
            agent = RandomAgent(args.seed)
        elif args.agent == "mash_a":
            agent = MashA(args.seed)
        elif args.agent == "ppo":
            agent = PPOAgent(args.seed)
        elif args.agent == "ppo_ft":
            agent = PPOAgent(args.seed, PPO_FT_POLICY)
        elif args.agent == "ppo_ft2":
            agent = PPOAgent(args.seed, PPO_FT2_POLICY)
        else:
            agent = PixelAgent(kb, env.console, args.seed, learn=True, transfer="bounded", hp_reward=1.0,
                               battle_goal_only=GOAL_ONLY)
        ref = referee_for(CHECKPOINTS[args.game][0])
        budget = BUDGET[env.console]
        first = ref.snapshot(referee_handle(env))
        base_levels = sum(first.party_levels) if first.valid else 0
        base_count = first.party_count if first.valid else 0
        battles, blackouts, prev_battle, max_levels, max_count = int(bool(first.in_battle)), 0, bool(first.in_battle), base_levels, base_count
        cp_battle_open = bool(first.in_battle)  # the checkpoint's own battle
        cp_outcome = "none"  # won / lost / fled_or_caught / open (CP-B can only be won or lost)
        hp_trace: list[float] = []
        cp_gauge_won: bool | None = None
        survived = 0
        cp_end: int | None = None
        from ares_u.pixel.agent import perceive

        won = finished = 0
        first_win: int | None = None
        foe_min = 1.0
        timeline: list[list[float]] = []
        unverified: set[str] = set()
        last = first
        while env.frame_count < budget:
            agent.step(view)
            try:
                snap = ref.snapshot(referee_handle(env))
            except Exception:
                continue
            if not snap.valid:
                continue
            unverified.update(snap.unverified)
            last = snap
            if snap.in_battle:
                bars = perceive(env.observe()).bars
                if len(bars) >= 2:
                    foe_min = min(foe_min, bars[0])
            if snap.in_battle and not prev_battle:
                battles += 1
                foe_min = 1.0
            if prev_battle and not snap.in_battle:
                finished += 1
                if snap.party_hp_frac > 0.0:
                    survived += 1
                if cp_battle_open:
                    cp_battle_open = False
                    cp_end = env.frame_count
                    if snap.party_hp_frac == 0.0:
                        cp_outcome = "lost"
                    elif foe_min <= 0.02:
                        cp_outcome = "won"
                    else:
                        cp_outcome = "won" if args.game.endswith("_B") else "fled_or_caught"
                    cp_gauge_won = foe_min <= 0.02
                if foe_min <= 0.02:
                    won += 1
                    if first_win is None:
                        first_win = env.frame_count
            prev_battle = bool(snap.in_battle)
            if 1 <= snap.party_count <= 6:
                max_count = max(max_count, snap.party_count)
                max_levels = max(max_levels, sum(snap.party_levels))
                if snap.party_hp_frac == 0.0:
                    blackouts += 1
                hp_trace.append(float(snap.party_hp_frac))
            timeline.append([env.frame_count, battles, max_levels - base_levels, max_count - base_count,
                             round(float(snap.party_hp_frac), 3)])
        out_kb = None
        if isinstance(agent, PixelAgent):
            agent.kb.credit(f"t3:{CHECKPOINTS[args.game][0]}", env.frame_count, kb.sha256())
            if args.kb_out:
                agent.kb.save(args.kb_out)
                out_kb = args.kb_out
        res = {"game": CHECKPOINTS[args.game][0], "checkpoint_id": args.game, "seed": args.seed, "agent": args.agent,
               "agent_version": AGENT_VERSION, "checkpoint": CHECKPOINTS[args.game][1], "checkpoint_sha1": state_sha,
               "budget": budget, "safety_limit_hit": bool(prev_battle and env.frame_count >= budget),
               "cp_outcome": "open" if cp_battle_open else cp_outcome, "cp_gauge_won": cp_gauge_won,
               "cp_end_at": cp_end, "survived": survived,
               "kb_in": None if args.kb == "none" else args.kb, "kb_in_sha": kb.sha256(), "kb_out": out_kb,
               "kb_games": list(dict.fromkeys(str(p["game"]) for p in kb.provenance)),
               "battles": battles, "finished": finished, "won": won, "first_win_at": first_win,
               "win_rate": won / finished if finished else math.nan,
               "levels_gained": max_levels - base_levels, "captures": max_count - base_count,
               "blackouts": int(blackouts > 0), "final_hp": float(last.party_hp_frac) if last.valid else math.nan,
               "unverified": sorted(unverified), "steps": agent.n_steps, "timeline": timeline,
               "log": [list(e) for e in env.log], "frames": env.frame_count}
    finally:
        try:
            env.close()
        except PermissionError:  # DeSmuME keeps its throw-away RTC movie open after a savestate load (temp file)
            pass
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("checkpoint_id", "seed", "agent", "cp_outcome", "battles", "won", "finished", "captures",
                                          "blackouts", "final_hp")}), flush=True)
    return 0


def run_one(game: str, seed: int, agent: str, kb: Path | None) -> None:
    out = OUT / agent / f"{game}_s{seed}.json"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(Path(__file__)), "episode", "--game", game, "--seed", str(seed), "--agent", agent,
           "--kb", str(kb) if kb else "none", "--out", str(out)]
    if agent in ("empty", "chain"):
        cmd += ["--kb-out", str(out.with_name(f"{game}_s{seed}_kb.json"))]
    with out.with_suffix(".log").open("w", encoding="utf-8") as fh:
        subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, check=False)
    print(f"[{'done' if out.exists() else 'FAIL'}] {agent:6s} {game:8s} s{seed}", flush=True)


def chain(seed: int) -> None:
    for game in ORDER:
        kb = chain_kb(game, seed) if game != ORDER[0] else None
        run_one(game, seed, "chain", kb)


def cmd_run(args: argparse.Namespace) -> int:
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(chain, s) for s in args.seeds] if "chain" in args.agents else []
        futs += [pool.submit(run_one, g, s, a, None) for s in args.seeds for g in ORDER
                 for a in args.agents if a != "chain"]
        for f in futs:
            f.result()
    return 0


def load(agent: str) -> dict[tuple[str, int], dict[str, Any]]:
    out = {}
    for path in sorted((OUT / agent).glob("*_s*.json")):
        if path.name.endswith("_kb.json"):
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        out[(r["checkpoint_id"], int(r["seed"]))] = r
    return out


def primary(r: dict[str, Any]) -> float:
    """Per-episode primary score: CP-B = won (1) / not (0) minus a small time term; CP-A = battles survived."""
    if r["checkpoint_id"].endswith("_B"):
        won = r["cp_outcome"] == "won"
        return (1.0 - (r["cp_end_at"] or r["budget"]) / (10.0 * r["budget"])) if won else 0.0
    return float(r["survived"])


def cmd_report(args: argparse.Namespace) -> int:
    from scipy.stats import binomtest, wilcoxon

    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    data = {a: load(a) for a in AGENTS}
    names = {"random": "azar", "mash_a": "siempre A", "ppo": "PPO (E4)", "ppo_ft": "PPO combate (ajustado)", "ppo_ft2": "PPO combate ronda 2",
             "empty": "agente sin KB",
             "chain": "agente con KB previa"}
    lines = ["# T3: combate desde puntos de control (primer Pokémon ya en el equipo)", "",
             "Mismo estado inicial, semilla y límite de seguridad (GB/GBA 24k fotogramas = 6,7 min de juego; DS 16k). "
             "CP-B: combate contra entrenador/rival (no se puede huir). CP-A: combate salvaje y luego juego libre.", "",
             "## CP-B: tasa de victoria del combate del punto de control", "",
             "| punto | " + " | ".join(names[a] for a in AGENTS) + " |", "|---|" + "---|" * len(AGENTS)]
    summary: dict[str, Any] = {"cp_b": {}, "cp_a": {}}
    for cp in [c for c in ORDER if c.endswith("_B")]:
        cells = []
        for a in AGENTS:
            rs = [r for (c, _), r in data[a].items() if c == cp]
            if not rs:
                cells.append("-")
                continue
            w = [r for r in rs if r["cp_outcome"] == "won"]
            t = [r["cp_end_at"] / 60.0 for r in w if r["cp_end_at"]]
            summary["cp_b"].setdefault(cp, {})[a] = {"won": len(w), "n": len(rs), "median_s": float(np.median(t)) if t else None}
            cells.append(f"{len(w)}/{len(rs)}" + (f" ({np.median(t):.0f} s)" if t else ""))
        lines.append(f"| {cp} | " + " | ".join(cells) + " |")
    lines += ["", "## CP-A: combates superados, capturas y derrotas por episodio (media)", "",
              "| punto | agente | n | combates superados | capturas | derrotas totales | PS final |", "|---|---|---|---|---|---|---|"]
    for cp in [c for c in ORDER if c.endswith("_A")]:
        for a in AGENTS:
            rs = [r for (c, _), r in data[a].items() if c == cp]
            if not rs:
                continue
            summary["cp_a"].setdefault(cp, {})[a] = {"survived": float(np.mean([r["survived"] for r in rs])),
                                                     "captures": float(np.mean([r["captures"] for r in rs])),
                                                     "blackouts": int(sum(r["blackouts"] for r in rs)), "n": len(rs)}
            lines.append(f"| {cp} | {names[a]} | {len(rs)} | {np.mean([r['survived'] for r in rs]):.2f} | "
                         f"{np.mean([r['captures'] for r in rs]):.2f} | {sum(r['blackouts'] for r in rs)}/{len(rs)} | "
                         f"{np.nanmean([r['final_hp'] for r in rs]):.2f} |")
    lines += ["", "## Comparaciones pareadas del puntaje primario (punto×semilla)", "",
              "| A → B | pares | B mejor | B peor | empates | p (signos) |", "|---|---|---|---|---|---|"]
    for a, b in (("random", "mash_a"), ("random", "ppo"), ("random", "empty"), ("mash_a", "empty"), ("ppo", "empty"), ("empty", "chain"), ("ppo", "chain"),
                 ("mash_a", "chain")):
        keys = [k for k in data[b] if k in data[a]]
        if not keys:
            continue
        d = np.array([primary(data[b][k]) - primary(data[a][k]) for k in keys])
        better, worse = int((d > 0).sum()), int((d < 0).sum())
        p = float(binomtest(better, better + worse).pvalue) if better + worse else math.nan
        summary[f"{a}|{b}"] = {"n": len(keys), "better": better, "worse": worse, "p": p}
        lines.append(f"| {names[a]} → {names[b]} | {len(keys)} | {better} | {worse} | {len(keys) - better - worse} | {p:.3g} |")
    held = ("emerald_A", "platino_A", "negro_B")
    for split, cps in (("vistos", [c for c in ORDER if c not in held]), ("no vistos", list(held)),
                       ("DS no vistos", ["platino_A", "negro_B"])):
        for a, b in (("ppo", "ppo_ft"), ("mash_a", "ppo_ft"), ("ppo", "ppo_ft2"), ("ppo_ft", "ppo_ft2")):
            keys = [k for k in data[b] if k in data[a] and k[0] in cps]
            if not keys:
                continue
            d = np.array([primary(data[b][k]) - primary(data[a][k]) for k in keys])
            better, worse = int((d > 0).sum()), int((d < 0).sum())
            p = float(binomtest(better, better + worse).pvalue) if better + worse else math.nan
            summary[f"{a}|{b}|{split}"] = {"n": len(keys), "better": better, "worse": worse, "p": p}
            lines.append(f"| {names[a]} → {names[b]} ({split}) | {len(keys)} | {better} | {worse} | "
                         f"{len(keys) - better - worse} | {p:.3g} |")
    elo = {a: 1500.0 for a in AGENTS if data[a]}
    keys_all = sorted(set().union(*[set(d) for d in data.values()]))
    for _ in range(30):
        for k in keys_all:
            present = [a for a in elo if k in data[a]]
            for i2, a in enumerate(present):
                for b in present[i2 + 1:]:
                    sa = float(np.sign(primary(data[a][k]) - primary(data[b][k])) * 0.5 + 0.5)
                    ea = 1.0 / (1.0 + 10 ** ((elo[b] - elo[a]) / 400.0))
                    elo[a] += 4.0 * (sa - ea)
                    elo[b] -= 4.0 * (sa - ea)
    summary["elo"] = elo
    lines += ["", "## Elo (duelos por episodio con el puntaje primario)", "", "| agente | Elo |", "|---|---|"]
    lines += [f"| {names[a]} | {v:.0f} |" for a, v in sorted(elo.items(), key=lambda t: -t[1])]
    gauge = [(r["cp_gauge_won"], r["cp_outcome"] == "won") for d in data.values() for r in d.values()
             if r["checkpoint_id"].endswith("_B") and r["cp_outcome"] in ("won", "lost")]
    if gauge:
        agree = sum(bool(g) == w for g, w in gauge)
        lines += ["", f"Validación del detector de victoria por píxeles (barra rival vacía) contra la regla RAM en CP-B: "
                  f"coincide en {agree}/{len(gauge)} combates decididos."]
        summary["gauge_agreement"] = [agree, len(gauge)]
    (OUT / "report.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    # LaTeX summary for the report and the slides (one row per technique)
    tex = ["\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
           "Técnica & CP-B ganados & s hasta ganar & CP-A superados & capturas & Elo \\\\", "\\midrule"]
    for a in AGENTS:
        if a not in elo:
            continue
        bw = sum(v[a]["won"] for v in summary["cp_b"].values() if a in v)
        bn = sum(v[a]["n"] for v in summary["cp_b"].values() if a in v)
        ts = [r["cp_end_at"] / 60.0 for (c, _), r in data[a].items()
              if c.endswith("_B") and r["cp_outcome"] == "won" and r["cp_end_at"]]
        ar = [r for (c, _), r in data[a].items() if c.endswith("_A")]
        tex.append(f"{names[a]} & {bw}/{bn} & {np.median(ts):.0f} & {np.mean([r['survived'] for r in ar]):.2f} & "
                   f"{np.mean([r['captures'] for r in ar]):.2f} & {elo[a]:.0f} \\\\" if ts and ar else
                   f"{names[a]} & {bw}/{bn} & -- & -- & -- & {elo[a]:.0f} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    gen = ROOT / "informe" / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    (gen / f"tab_{OUT.name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    def cmp_text(key: str, label: str) -> str:
        c = summary.get(key)
        if not c:
            return f"{label}: pendiente"
        return f"{label}: mejor en {c['better']}, peor en {c['worse']} de {c['n']} ($p={c['p']:.2g}$)"

    rank = " $>$ ".join(names[a] for a, _ in sorted(elo.items(), key=lambda t: -t[1]))
    reading = ["\\begin{itemize}",
               f"\\item {cmp_text('empty|chain', 'Con KB previa vs sin ella')}.",
               f"\\item {cmp_text('ppo|empty', 'Nuestro agente vs PPO')}.",
               f"\\item {cmp_text('mash_a|empty', 'Nuestro agente vs siempre A')}.",
               f"\\item Elo: {rank}.", "\\end{itemize}"]
    (gen / f"{OUT.name}_reading.tex").write_text("\n".join(reading) + "\n", encoding="utf-8")

    def short(key: str) -> str:
        c = summary.get(key)
        if not c:
            return "pendiente"
        mant, _, ex = f"{c['p']:.2g}".partition("e")
        pv = f"{mant}\\times10^{{{int(ex)}}}" if ex else mant
        return f"{c['better']} frente a {c['worse']} pares, $p={pv}$"

    para = (f"En el cartucho, la política PPO de E4, entrenada para explorar (no para combatir) y nunca en estos puntos, supera al azar "
            f"({short('random|ppo')}), y también la heurística \\emph{{siempre A}} ({short('random|mash_a')}). "
            f"El agente E7 no: queda por debajo de PPO ({short('ppo|empty')}) y de \\emph{{siempre A}} "
            f"({short('mash_a|empty')}), cerca del azar; la hipótesis es que la novedad visual premia abrir la mochila y "
            f"el equipo en vez de atacar (la variante 0.5 lo pone a prueba). Con la KB de puntos anteriores mejora en {short('empty|chain')} (no significativo). "
            f"El detector de victoria por píxeles coincide con la regla RAM solo en "
            f"{summary.get('gauge_agreement', [0, 0])[0]}/{summary.get('gauge_agreement', [0, 0])[1]} combates: por eso "
            f"no se usó como métrica primaria. Ajustada con PPO desde píxeles en seis puntos (GPU, $3\\cdot10^5$ pasos), "
            f"la misma red mejora en los puntos de entrenamiento ({short('ppo|ppo_ft|vistos')}) y gana el rival de Rojo "
            f"6 de 10 veces, pero no en puntos de juegos no usados ({short('ppo|ppo_ft|no vistos')}); una segunda ronda con más juegos mejora "
            f"aún más lo visto ({short('ppo|ppo_ft2|vistos')}) y empeora en la DS no vista ({short('ppo|ppo_ft2|DS no vistos')}): se especializa. "
            f"Una auditoría posterior mostró que en CP-A la métrica premia la velocidad (combates por minuto) y que "
            f"\\emph{{siempre A}} es determinista; sin el término de tiempo, las técnicas salvo el azar no se distinguen.")
    (gen / f"{OUT.name}_reading_report.tex").write_text(para + "\n", encoding="utf-8")
    text = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("episode")
    e.add_argument("--game", required=True, choices=ORDER, help="checkpoint id, e.g. rojo_A")
    e.add_argument("--seed", type=int, required=True)
    e.add_argument("--agent", required=True, choices=AGENTS)
    e.add_argument("--kb", default="none")
    e.add_argument("--kb-out", default="")
    e.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    r.add_argument("--workers", type=int, default=15)
    r.add_argument("--agents", nargs="+", default=["random", "mash_a", "ppo", "empty", "chain"])
    sub.add_parser("report")
    args = ap.parse_args(argv)
    return {"episode": cmd_episode, "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
