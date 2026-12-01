"""Simple, one-message charts for the slides (large fonts, Pokemon gen 1-3 palette). Every number is read from the
experiment outputs; nothing is typed by hand.

    .venv/Scripts/python.exe scripts/slide_charts.py     # -> informe/figs/s_*.png
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("ARES_T3_TAG", "t3")
from scripts import pixel_t3 as t3  # noqa: E402
from scripts import pixel_transfer as px  # noqa: E402

RED, BLUE, YELLOW, GREEN, GRAY, DARK = "#e3350d", "#2a75bb", "#ffcb05", "#3fa34d", "#a0a0a0", "#30343f"
FIGS = ROOT / "informe" / "figs"
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.family": "DejaVu Sans"})


def save(fig: Any, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGS / name, dpi=170, transparent=False, facecolor="white")
    plt.close(fig)
    print(FIGS / name)


def bars(ax: Any, labels: list[str], values: list[float], colors: list[str], fmt: str, top: float) -> None:
    ax.bar(range(len(values)), values, color=colors, edgecolor=DARK, linewidth=1.5)
    ax.set_xticks(range(len(values)), labels)
    ax.set_ylim(0, top)
    for i, v in enumerate(values):
        ax.text(i, v + top * 0.02, fmt.format(v), ha="center", fontsize=15, fontweight="bold")


def combat_e1() -> None:
    s = json.loads((ROOT / "artifacts/ares_u/battle/final/summary.json").read_text(encoding="utf-8"))
    base = s["baselines"]["matrix"]["gen3"]
    labels = ["azar", "DQN\n(curso)", "Transformer\ncon IDs", "Transformer\nsin IDs"]
    keys = [None, "dqn", "ppo_ids", "ppo"]
    vals = [base["random"]["greedy"]["score"]] + [float(s["table"][k]["gen3"]["greedy"]["mean"]) for k in keys[1:]]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bars(ax, labels, vals, [GRAY, BLUE, BLUE, RED], "{:.2f}", 0.7)
    ax.axhline(0.5, color=DARK, ls="--", lw=2)
    ax.text(-0.45, 0.515, "heurística Greedy", fontsize=12, ha="left", va="bottom")
    ax.set_ylabel("puntaje vs Greedy")
    ax.set_title("Gen 3 nunca vista (entrenado solo con Gen 1)", fontsize=15)
    save(fig, "s_combat_gen3.png")
    ineff = [base["random"]["greedy"]["ineffective_rate"]] + [s["table"][k]["gen3"]["greedy"]["ineffective_rate"]
                                                               for k in keys[1:]]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    vals2 = [100 * v for v in ineff]
    bars(ax, labels, vals2, [GRAY, BLUE, BLUE, RED], "{:.2f}%", max(vals2) * 1.25)
    ax.set_ylabel("% ataques contra inmunidad")
    ax.set_title("Errores de tipo en Gen 3 nunca vista", fontsize=15)
    save(fig, "s_combat_types.png")


def interface() -> None:
    e, c = px.load("x2", "empty"), px.load("x2", "chain")
    games = list(px.CURRICULUM[1:])
    short = {"cristal": "Cristal", "firered": "R.Fuego", "emerald": "Esmer.", "platino": "Platino",
             "heartgold": "HGold", "negro": "Negro", "negro2": "Negro 2"}
    gains = []
    for g in games:
        r = [math.log(px.censored(c[k]) / px.censored(e[k])) for k in c if k[0] == g and k in e]
        gains.append(100 * (1 - math.exp(float(np.median(r)))))
    fig, ax = plt.subplots(figsize=(10, 4.4))
    cols = [GREEN if v > 0 else RED for v in gains]
    ax.bar(range(len(games)), gains, color=cols, edgecolor=DARK, linewidth=1.5)
    ax.axhline(0, color=DARK, lw=1.5)
    ax.axvspan(2.5, 6.5, color=BLUE, alpha=0.08)
    ax.text(4.5, max(gains) * 0.95, "Nintendo DS: no usados para diseñar", ha="center", color=BLUE, fontsize=13)
    ax.set_xticks(range(len(games)), [short[g] for g in games])
    for i, v in enumerate(gains):
        ax.text(i, v + (1.2 if v >= 0 else -3.5), f"{v:.0f}%", ha="center", fontsize=14, fontweight="bold")
    ax.set_ylabel("% menos tiempo hasta\nllegar al mundo")
    ax.set_title("Con lo aprendido en los juegos anteriores (mediana de 10 semillas)", fontsize=14)
    save(fig, "s_interface.png")


def naive_vs_bounded() -> None:
    rep1 = json.loads((ROOT / "artifacts/pixel/transfer/x1/report.json").read_text(encoding="utf-8"))
    rep2 = json.loads((ROOT / "artifacts/pixel/transfer/x2/report.json").read_text(encoding="utf-8"))
    naive = rep1["loo"]["overall"]["median_ratio"]
    bounded = rep2["chain"]["overall"]["median_ratio"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    vals = [100 * (naive - 1), 100 * (bounded - 1)]
    ax.bar([0, 1], vals, color=[RED, GREEN], edgecolor=DARK, linewidth=1.5)
    ax.axhline(0, color=DARK, lw=1.5)
    ax.set_xticks([0, 1], ["copiar todo\n(ingenua)", "creencia acotada\n(propuesta)"])
    for i, v in enumerate(vals):
        ax.text(i, v + 3 if v > 0 else v / 2, f"{v:+.0f}%", ha="center", va="bottom" if v > 0 else "center",
                fontsize=17, fontweight="bold", color=DARK if v > 0 else "white")
    ax.set_ylim(min(vals) - 8, max(vals) * 1.25)
    ax.set_ylabel("tiempo vs empezar de cero")
    ax.set_title("Cómo se transfiere importa", fontsize=15)
    save(fig, "s_naive.png")


def t3_hard_easy() -> None:
    data = {a: t3.load(a) for a in t3.AGENTS}
    agents = [a for a in ("mash_a", "ppo", "ppo_ft", "chain") if data[a]]
    names = {"mash_a": "siempre A", "ppo": "PPO\nsin ajustar", "ppo_ft": "PPO\nentrenado", "chain": "agente\nbase conoc."}
    cols = {"mash_a": GRAY, "ppo": BLUE, "ppo_ft": "#1b4f8a", "chain": RED}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, (title, cps) in zip(axes, (("Entrenadores fáciles", ("firered_B", "negro_B")),
                                       ("Entrenadores difíciles", ("rojo_B", "cristal_B")))):
        vals = []
        for a in agents:
            rs = [r for (cp, _), r in data[a].items() if cp in cps]
            vals.append(100 * sum(r["cp_outcome"] == "won" for r in rs) / max(1, len(rs)))
        bars(ax, [names[a] for a in agents], vals, [cols[a] for a in agents], "{:.0f}%", 115)
        ax.set_title(title, fontsize=15)
    axes[0].set_ylabel("% combates ganados")
    save(fig, "s_t3_trainers.png")


def training_curve() -> None:
    rows = [json.loads(x) for x in (ROOT / "artifacts/pixel/battle_ppo/metrics.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    st = np.array([r["steps"] for r in rows]) / 1e3
    for key, title, color, name in (("ep_damage", "Rivales derrotados por episodio (1 = una barra de PS)", RED, "s_train_damage.png"),
                                    ("ep_wins", "Rivales debilitados por episodio", BLUE, "s_train_wins.png")):
        y = np.array([np.nan if r.get(key) is None else r[key] for r in rows], dtype=float)
        k = 8
        yy = np.convolve(np.nan_to_num(y, nan=float(np.nanmean(y))), np.ones(k) / k, mode="valid")
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.plot(st, y, color=color, alpha=0.25, lw=1.5)
        ax.plot(st[k - 1:], yy, color=color, lw=4)
        ax.set_xlabel("pasos de entrenamiento (miles)")
        ax.set_title(title, fontsize=15)
        save(fig, name)


def ppo_ft_eval() -> None:
    data = {a: t3.load(a) for a in ("ppo", "ppo_ft")}
    if not data["ppo_ft"]:
        return
    held = ("emerald_A", "platino_A", "negro_B")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, (title, cps) in zip(axes, (("Puntos de entrenamiento", [c for c in t3.ORDER if c not in held]),
                                       ("Puntos NUNCA vistos (Esmeralda, Platino, Negro)", list(held)))):
        vals = []
        for a in ("ppo", "ppo_ft"):
            rs = [r for (cp, _), r in data[a].items() if cp in cps]
            vals.append(float(np.mean([r["survived"] for r in rs])) if rs else 0.0)
        bars(ax, ["antes", "después"], vals, [BLUE, "#1b4f8a"], "{:.1f}", max(vals) * 1.3 + 0.1)
        ax.set_title(title, fontsize=14)
        ax.set_ylabel("combates superados por episodio")
    save(fig, "s_ppo_ft.png")


def main() -> int:
    combat_e1()
    interface()
    naive_vs_bounded()
    t3_hard_easy()
    training_curve()
    ppo_ft_eval()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
