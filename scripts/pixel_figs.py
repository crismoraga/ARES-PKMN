"""Figures of the pixel-only transfer experiments (x2 T1, t2x T2 and its ablations) for the report and the slides.

    .venv/Scripts/python.exe scripts/pixel_figs.py     # -> informe/figs/pixel_transfer.pdf (+ .png)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import pixel_transfer as px  # noqa: E402
from scripts import pixel_transfer_t2 as p2  # noqa: E402

SHORT = {"rojo": "Rojo", "cristal": "Cristal", "firered": "R.Fuego", "emerald": "Esmer.", "platino": "Platino",
         "heartgold": "HGold", "negro": "Negro", "negro2": "Negro 2"}
NDS = ("platino", "heartgold", "negro", "negro2")


def t1_ratios(cond: str) -> dict[str, list[float]]:
    e, t = px.load("x2", "empty"), px.load("x2", cond)
    out: dict[str, list[float]] = {}
    for (g, s), res in t.items():
        if (g, s) in e:
            out.setdefault(g, []).append(px.censored(res) / px.censored(e[(g, s)]))
    return out


def t2_ratios(cond: str) -> dict[str, list[float]]:
    own, t = p2.load("t2x", "own"), p2.load("t2x", cond)
    out: dict[str, list[float]] = {}
    for (g, s), res in t.items():
        if (g, s) in own and g != "rojo":
            a, b = own[(g, s)]["metrics"]["tiles"], res["metrics"]["tiles"]
            out.setdefault(g, []).append((b + 1) / (a + 1))
    return out


def strip(ax: Axes, data: dict[str, list[float]], games: list[str], offset: float, color: str, label: str) -> None:
    rng = np.random.default_rng(0)
    labelled = False
    for i, g in enumerate(games):
        vals = data.get(g, [])
        if not vals:
            continue
        x = i + offset + rng.uniform(-0.08, 0.08, len(vals))
        ax.scatter(x, vals, s=12, color=color, alpha=0.55, linewidths=0, label=None if labelled else label)
        labelled = True
        ax.plot([i + offset - 0.18, i + offset + 0.18], [float(np.median(vals))] * 2, color=color, lw=2.2)


def main() -> int:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), gridspec_kw={"width_ratios": [8, 7]})
    games = list(px.CURRICULUM)
    ax = axes[0]
    strip(ax, t1_ratios("chain"), games, -0.2, "#c0392b", "cadena")
    strip(ax, t1_ratios("loo"), games, 0.2, "#7f8c8d", "fusión de los otros 7")
    ax.axhline(1, color="k", lw=0.8)
    ax.axvspan(3.5, 7.5, color="#2e86c1", alpha=0.07)
    ax.text(5.5, 3.6, "DS: no usados para diseñar", ha="center", fontsize=8, color="#2e86c1")
    ax.set_yscale("log")
    ax.set_ylim(0.2, 5)
    ax.set_xticks(range(len(games)), [SHORT[g] for g in games], fontsize=8)
    ax.set_ylabel("fotogramas con KB / sin KB\n(<1 = más rápido)", fontsize=8)
    ax.set_title("(a) T1: encendido → primeros pasos (10 semillas)", fontsize=9)
    ax.legend(fontsize=7, loc="lower left")
    ax = axes[1]
    g2 = games[1:]
    variants = [("chain", "#c0392b", "cadena completa", -0.25), ("novalues", "#27ae60", "sin valores de acción", 0.0),
                ("onlyvalues", "#8e44ad", "solo valores de acción", 0.25)]
    for cond, color, label, off in variants:
        if (p2.OUT / "t2x" / cond).exists():
            strip(ax, t2_ratios(cond), g2, off, color, label)
    ax.axhline(1, color="k", lw=0.8)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 20)
    ax.set_xticks(range(len(g2)), [SHORT[g] for g in g2], fontsize=8)
    ax.set_ylabel("casillas con KB previa / solo KB propia\n(>1 = explora más)", fontsize=8)
    ax.set_title("(b) T2: exploración desde el mismo estado", fontsize=9)
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    out = ROOT / "informe" / "figs" / "pixel_transfer"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=150)
    print(out.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
