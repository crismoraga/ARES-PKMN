"""T3 figures for the slides: win rate on hard vs easy trainer checkpoints per technique, and Elo.

Hard = checkpoints where always-A never wins (rojo_B, cristal_B); easy = where it always wins (firered_B, negro_B).
    .venv/Scripts/python.exe scripts/t3_figs.py   # -> informe/figs/t3_bars.png
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("ARES_T3_TAG", "t3")
from scripts import pixel_t3 as t3  # noqa: E402

NAMES = {"random": "azar", "mash_a": "siempre A", "ppo": "PPO (E4)", "ppo_ft": "PPO combate\n(entrenado)",
         "empty": "agente KB\nsin previo", "chain": "agente KB\ncon previo"}
COLORS = {"random": "#95a5a6", "mash_a": "#7f8c8d", "ppo": "#2a75bb", "ppo_ft": "#1b4f8a", "empty": "#e3350d",
          "chain": "#b3261e"}


def main() -> int:
    data = {a: t3.load(a) for a in t3.AGENTS}
    agents = [a for a in ("random", "mash_a", "ppo", "ppo_ft", "empty", "chain") if data[a]]
    groups = {"difíciles (Rojo rival, Cristal entrenador)": ("rojo_B", "cristal_B"),
              "fáciles (R. Fuego entrenador, Negro rival)": ("firered_B", "negro_B")}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), gridspec_kw={"width_ratios": [1, 1, 1]})
    for ax, (label, cps) in zip(axes[:2], groups.items()):
        rates = []
        for a in agents:
            rs = [r for (c, _), r in data[a].items() if c in cps]
            rates.append(100 * sum(r["cp_outcome"] == "won" for r in rs) / max(1, len(rs)))
        ax.bar(range(len(agents)), rates, color=[COLORS[a] for a in agents])
        ax.set_xticks(range(len(agents)), [NAMES[a] for a in agents], fontsize=7)
        ax.set_ylim(0, 100)
        ax.set_ylabel("% combates ganados", fontsize=8)
        ax.set_title(f"Entrenadores {label}", fontsize=9)
        for i, v in enumerate(rates):
            ax.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=7)
    rep = json.loads((t3.OUT / "report.json").read_text(encoding="utf-8"))
    elo = rep.get("elo", {})
    order = sorted([a for a in agents if a in elo], key=lambda a: -elo[a])
    axes[2].barh([NAMES[a].replace("\n", " ") for a in order][::-1], [elo[a] for a in order][::-1],
                 color=[COLORS[a] for a in order][::-1])
    axes[2].set_xlim(1350, max(elo.values()) + 40)
    axes[2].set_title("Elo (duelos por episodio, 9 puntos × 10 semillas)", fontsize=9)
    axes[2].tick_params(labelsize=7)
    fig.tight_layout()
    out = ROOT / "informe" / "figs" / "t3_bars.png"
    fig.savefig(out, dpi=160)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
