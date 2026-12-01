"""'How the agent learns' figure for the slides and the report: comparison of techniques on what transfers.

(a) Combat (E1): score against Greedy on Gen 3 species NEVER seen in training, during training (monitoring
    evaluation, 400 battles, never used to select anything), mean +- sd over 5 seeds, per technique.
(b) Combat notions (E1): share of damaging moves thrown into a type immunity on unseen Gen 3 (test battles).
(c) Interface (E7): T1 frames relative to an empty KB, lap 1 (first pass of the curriculum) vs lap 2 (second
    pass, starting from everything lap 1 learned), per game; median over 10 seeds.

    .venv/Scripts/python.exe scripts/progress_figs.py   # -> informe/figs/progress.pdf (+ .png)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import pixel_transfer as px  # noqa: E402

E1 = ROOT / "artifacts" / "ares_u" / "battle" / "final"
METHODS = [("ppo", "PPO-Transformer sin IDs (propuesto)", "#c0392b"), ("bc_ppo", "BC→PPO", "#e67e22"),
           ("ppo_ids", "PPO-Transformer + IDs", "#8e44ad"), ("dqn", "DQN-MLP (curso)", "#2e86c1")]
SHORT = {"rojo": "Rojo", "cristal": "Cristal", "firered": "R.Fuego", "emerald": "Esmer.", "platino": "Platino",
         "heartgold": "HGold", "negro": "Negro", "negro2": "Negro 2"}


def curve(method: str) -> tuple[Any, Any, Any]:
    runs = []
    for seed_dir in sorted(p for p in (E1 / method).glob("seed*") if p.name[4:].isdigit()):
        pts = [json.loads(line) for line in (seed_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
               if '"eval"' in line]
        runs.append([(p["steps"], p["eval_greedy_gen3"]) for p in pts])
    n = min(len(r) for r in runs)
    steps = np.array([np.mean([r[i][0] for r in runs]) for i in range(n)])
    vals = np.array([[r[i][1] for r in runs] for i in range(n)])
    return steps, vals.mean(axis=1), vals.std(axis=1)


def main() -> int:
    summary = json.loads((E1 / "summary.json").read_text(encoding="utf-8"))
    base = summary["baselines"]["matrix"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), gridspec_kw={"width_ratios": [5, 3.2, 5]})
    ax = axes[0]
    for key, label, color in METHODS:
        x, m, s = curve(key)
        ax.plot(x / 1e6, m, color=color, lw=2 if key == "ppo" else 1.3, label=label)
        ax.fill_between(x / 1e6, m - s, m + s, color=color, alpha=0.12)
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.text(0.1, 0.505, "Greedy (heurística)", fontsize=7)
    rnd = base["gen3"]["random"]["greedy"]["score"]
    ax.axhline(rnd, color="gray", lw=0.8, ls=":")
    ax.text(0.1, rnd + 0.006, "azar", fontsize=7, color="gray")
    ax.set_xlabel("decisiones de entrenamiento (millones, solo especies Gen 1)", fontsize=8)
    ax.set_ylabel("puntaje vs Greedy en Gen 3 nunca vista", fontsize=8)
    ax.set_title("(a) Combate: aprende reglas que valen en otra generación", fontsize=9)
    ax.legend(fontsize=6.5, loc="lower right")
    ax.set_ylim(0.1, 0.62)
    ax = axes[1]
    rows = [("azar", base["gen3"]["random"]["greedy"]["ineffective_rate"], "gray")]
    for key, label, color in METHODS[::-1]:
        rows.append((label.split(" (")[0].replace("PPO-Transformer", "PPO-T"), summary["table"][key]["gen3"]["greedy"]["ineffective_rate"], color))
    ax.barh([r[0] for r in rows], [100 * r[1] for r in rows], color=[r[2] for r in rows])
    ax.set_xlabel("% de ataques contra una inmunidad", fontsize=8)
    ax.set_title("(b) Nociones de tipos en Gen 3 nunca vista", fontsize=9)
    ax.tick_params(axis="y", labelsize=7)
    ax = axes[2]
    e = px.load("x2", "empty")
    games = list(px.CURRICULUM)
    for cond, label, color, off in (("chain", "vuelta 1 (juegos anteriores)", "#c0392b", -0.15),
                                    ("lap2", "vuelta 2 (toda la saga una vez)", "#27ae60", 0.15)):
        t = px.load("x2", cond)
        if not t:
            continue
        meds = []
        for i, g in enumerate(games):
            r = [px.censored(t[k]) / px.censored(e[k]) for k in t if k[0] == g and k in e]
            meds.append(float(np.exp(np.median(np.log(r)))) if r else math.nan)
        ax.bar(np.arange(len(games)) + off, meds, width=0.3, color=color, label=label)
    ax.axhline(1, color="k", lw=0.8)
    ax.axvspan(3.5, 7.5, color="#2e86c1", alpha=0.07)
    ax.set_xticks(range(len(games)), [SHORT[g] for g in games], fontsize=7)
    ax.set_ylabel("fotogramas vs KB vacía (mediana, <1 mejor)", fontsize=8)
    ax.set_title("(c) Interfaz solo-píxeles: lo heredado acelera (vueltas 1 y 2)", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    out = ROOT / "informe" / "figs" / "progress"
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=150)
    print(out.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
