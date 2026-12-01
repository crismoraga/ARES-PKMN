"""Learning curves of the battle PPO fine-tuning (artifacts/pixel/battle_ppo/metrics.jsonl) -> informe/figs/battle_ppo.png.

    .venv/Scripts/python.exe scripts/battle_ppo_fig.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts" / "pixel" / "battle_ppo" / "metrics.jsonl"


def main() -> int:
    rows = [json.loads(line) for line in SRC.read_text(encoding="utf-8").splitlines() if line.strip()]
    steps = np.array([r["steps"] for r in rows]) / 1e3
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.8))
    for ax, key, label, color in ((axes[0], "ep_damage", "daño infligido por episodio\n(suma de caídas de la barra rival)", "#c0392b"),
                                  (axes[1], "ep_wins", "rivales debilitados por episodio", "#d4ac0d"),
                                  (axes[2], "a_share", "fracción de pulsaciones A", "#2e86c1")):
        y = np.array([np.nan if r.get(key) is None else r[key] for r in rows], dtype=float)
        ax.plot(steps, y, color=color, alpha=0.3, lw=1)
        k = 8
        if np.isfinite(y).sum() > k:
            yy = np.convolve(np.nan_to_num(y, nan=np.nanmean(y)), np.ones(k) / k, mode="valid")
            ax.plot(steps[k - 1:], yy, color=color, lw=2)
        ax.set_xlabel("pasos de entrenamiento (miles)", fontsize=8)
        ax.set_title(label, fontsize=9)
        ax.tick_params(labelsize=7)
    fig.suptitle("Ajuste fino PPO de la CNN de E4 para combatir (solo píxeles; 6 puntos de control de entrenamiento)",
                 fontsize=9)
    fig.tight_layout()
    out = ROOT / "informe" / "figs" / "battle_ppo"
    fig.savefig(out.with_suffix(".png"), dpi=150)
    fig.savefig(out.with_suffix(".pdf"))
    print(out.with_suffix(".png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
