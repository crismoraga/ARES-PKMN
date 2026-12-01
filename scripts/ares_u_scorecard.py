"""Tablero de veredictos: cada pregunta del proyecto con su métrica, su criterio de éxito y su resultado.

How ARES-U is measured, and how we know whether a result is good, in one place. Every row is computed
from the protocol outputs (nothing typed by hand) and states:

* the question, the metric (with its unit) and the baseline it is compared with;
* the success criterion, fixed before the result is looked at (E1: commit 53d61ec; E5: 392d951 and
  3e6e549; E3/E4: "the 95% interval excludes the reference value");
* the result with its 95% interval and the verdict: PASS (criterion met), FAIL (not met), PARTIAL (met in
  k of n games) or PENDING (runs not finished).

Intervals: battles use the paired battle-level bootstrap of ``ares_u.battle.paired``; exploration uses a
hierarchical bootstrap (resample seeds, then episodes within each seed; the same seeds for every arm, so
arms stay paired by seed). Exploration scores are normalised per game as (R - random) / (scratch - random):
0 = random play, 1 = the current practice (train that game from scratch with the same budget).

    python -m scripts.ares_u_scorecard
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "ares_u"
E3, E4 = ART / "e3", ART / "e4"
CHAIN = ("rojo", "cristal", "emerald", "platino", "negro")
HELD_OUT = ("heartgold", "negro2")
E3_GAMES = ("rojo", "cristal", "platino", "heartgold", "negro", "negro2")
TITLE = {"rojo": "Rojo", "cristal": "Cristal", "emerald": "Esmeralda", "platino": "Platino", "negro": "Negro",
         "heartgold": "HeartGold", "negro2": "Negro 2"}
DRAWS = 4000
PASS, FAIL, PARTIAL, PENDING = "PASS", "FAIL", "PARTIAL", "PENDING"


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def episodes(path: Path, key: str = "screens") -> NDArray[np.float64] | None:
    data = load(path)
    return None if data is None or key not in data else np.asarray(data[key], dtype=np.float64)


def baseline_path(game: str, method: str, seed: int) -> Path:
    if game == "emerald":
        return E4 / "baselines" / "emerald" / f"seed{seed}" / f"eval_{method}.json"
    return E3 / game / f"seed{seed}" / f"eval_{method}.json"


def arms_for(paths: Mapping[str, Callable[..., Path]], key: str = "screens") -> dict[str, list[NDArray[np.float64]]] | None:
    """Per-arm list of per-seed episode arrays, over the seeds where *every* arm exists (paired seeds)."""
    collected: dict[str, list[NDArray[np.float64]]] = {arm: [] for arm in paths}
    for seed in range(10):
        values = {arm: episodes(fn(seed), key) for arm, fn in paths.items()}
        if all(v is not None and len(v) for v in values.values()):
            for arm, v in values.items():
                collected[arm].append(v)  # type: ignore[arg-type]
    return collected if collected[next(iter(paths))] else None


def hboot(stat: Callable[[dict[str, float]], float], arms: dict[str, list[NDArray[np.float64]]], seed: int = 0
          ) -> tuple[float, float, float, int]:
    """(point, low, high, seeds) of ``stat`` with a hierarchical bootstrap (seeds, then episodes)."""
    rng = np.random.default_rng(seed)
    count = len(next(iter(arms.values())))
    point = stat({arm: float(np.mean([v.mean() for v in values])) for arm, values in arms.items()})
    samples = []
    for _ in range(DRAWS):
        chosen = rng.integers(count, size=count)
        means = {arm: float(np.mean([rng.choice(values[i], len(values[i])).mean() for i in chosen]))
                 for arm, values in arms.items()}
        value = stat(means)
        if np.isfinite(value):
            samples.append(value)
    low, high = np.percentile(samples, [2.5, 97.5]) if samples else (np.nan, np.nan)
    return point, float(low), float(high), count


def normalised(agent: str) -> Callable[[dict[str, float]], float]:
    def stat(m: dict[str, float]) -> float:
        span = m["scratch"] - m["random"]
        return (m[agent] - m["random"]) / span if abs(span) > 1e-9 else float("nan")
    return stat


def ci_text(point: float, low: float, high: float, digits: int = 2) -> str:
    return f"{point:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def verdict_count(passed: int, total: int) -> str:
    if total == 0:
        return PENDING
    return PASS if passed == total else FAIL if passed == 0 else PARTIAL


# ----------------------------------------------------------------------------- rows

def row(question: str, metric: str, criterion: str, result: str, verdict: str, source: str) -> dict[str, str]:
    return {"question": question, "metric": metric, "criterion": criterion, "result": result, "verdict": verdict,
            "source": source}


def metric_validity() -> dict[str, str]:
    summary = load(E3 / "summary.json")
    rho = summary["validation"]["spearman_rho"] if summary else None
    n = summary["validation"]["episodes"] if summary else 0
    return row("¿La métrica de exploración mide algo real?", "Spearman entre pantallas únicas y celdas RAM visitadas",
               "$\\rho \\geq 0.7$", f"$\\rho={rho:.2f}$ ($n={n}$)" if rho is not None else "--",
               PENDING if rho is None else PASS if rho >= 0.7 else FAIL, "E3")


def battle_rows() -> list[dict[str, str]]:
    paired = load(ART / "battle" / "final" / "paired.json")
    rows = []
    specs = (("H1", "¿El combate se transfiere a especies nunca vistas?", "puntaje PPO $-$ 0.5 contra Greedy, Gen2$^\\ast$/Gen3$^\\ast$"),
             ("H3", "¿La representación por atributos supera al DQN del curso?", "puntaje PPO $-$ DQN, Gen2$^\\ast$/Gen3$^\\ast$"),
             ("H2", "¿Quitar los IDs de especie ayuda a generalizar?", "puntaje PPO $-$ PPO+IDs, Gen2$^\\ast$/Gen3$^\\ast$"))
    for hid, question, metric in specs:
        tests = [t for t in (paired or {}).get("family", []) if t["id"] == hid]
        if not tests:
            rows.append(row(question, metric, "dif.\\ $>0$, $p_{\\mathrm{Holm}}<0.05$", "--", PENDING, "E1"))
            continue
        passed = sum(1 for t in tests if t["diff"] > 0 and t["p_holm"] < 0.05)
        result = "; ".join(f"{t['split'].replace('gen', 'G')}: {t['diff']:+.3f} ($p_H$={t['p_holm']:.2g})" for t in tests)
        rows.append(row(question, metric, "dif.\\ $>0$, $p_{\\mathrm{Holm}}<0.05$", result,
                        verdict_count(passed, len(tests)), "E1"))
    return rows


def cross_console() -> dict[str, str]:
    passed, total, parts = 0, 0, []
    for game in E3_GAMES:
        arms = arms_for({"zero_shot": lambda s, g=game: E3 / g / f"seed{s}" / "eval_zero_shot.json",
                         "random": lambda s, g=game: E3 / g / f"seed{s}" / "eval_random.json"})
        if arms is None:
            continue
        point, low, high, _ = hboot(lambda m: m["zero_shot"] - m["random"], arms)
        total += 1
        passed += int(low > 0)
        parts.append(f"{TITLE[game]} {point:+.0f}")
    return row("¿Lo aprendido en GBA sirve en otras consolas sin reentrenar?",
               "pantallas únicas: zero-shot $-$ azar, por juego nuevo", "IC95\\% $>0$",
               f"{passed}/{total}: " + ", ".join(parts) if total else "--", verdict_count(passed, total), "E3")


def curriculum_rows() -> list[dict[str, str]]:
    jump_pass = jump_total = gain_pass = gain_total = held_pass = held_total = 0
    jumps, gains, helds, forgets = [], [], [], []
    forget_values = []
    for stage, game in enumerate(CHAIN):
        base = {"random": lambda s, g=game: baseline_path(g, "random", s),
                "scratch": lambda s, g=game: baseline_path(g, "scratch", s)}
        if stage > 0:
            arms = arms_for({**base, "agent": lambda s, st=stage - 1, g=game:
                             E4 / "finetune" / f"seed{s}" / f"after{st}_on_{g}.json"})
            if arms is not None:
                point, low, high, _ = hboot(normalised("agent"), arms)
                jump_total += 1
                jump_pass += int(low > 0)
                jumps.append(f"{TITLE[game]} {point:.2f}")
            arms = arms_for({**base, "agent": lambda s, st=stage, g=game:
                             E4 / "finetune" / f"seed{s}" / f"after{st}_on_{g}.json"})
            if arms is not None:
                point, low, high, _ = hboot(normalised("agent"), arms)
                gain_total += 1
                gain_pass += int(low > 1)
                gains.append(f"{TITLE[game]} {ci_text(point, low, high)}")
        if stage < len(CHAIN) - 1:
            arms = arms_for({**base,
                             "own": lambda s, st=stage, g=game: E4 / "finetune" / f"seed{s}" / f"after{st}_on_{g}.json",
                             "last": lambda s, g=game: E4 / "finetune" / f"seed{s}" / f"after{len(CHAIN) - 1}_on_{g}.json"})
            if arms is not None:
                point, low, high, _ = hboot(lambda m: normalised("last")(m) - normalised("own")(m), arms)
                forget_values.append((point, low, high))
                forgets.append(f"{TITLE[game]} {point:+.2f}")
    for game in HELD_OUT:
        arms = arms_for({"random": lambda s, g=game: baseline_path(g, "random", s),
                         "scratch": lambda s, g=game: baseline_path(g, "scratch", s),
                         "agent": lambda s, g=game: E4 / "finetune" / f"seed{s}" / f"after{len(CHAIN) - 1}_on_{g}.json"})
        if arms is not None:
            point, low, high, _ = hboot(normalised("agent"), arms)
            held_total += 1
            held_pass += int(low > 0)
            helds.append(f"{TITLE[game]} {ci_text(point, low, high)}")
    forget_pass = sum(1 for _, low, _ in forget_values if low >= 0) + \
        sum(1 for _, low, high in forget_values if low < 0 <= high)
    return [
        row("¿Arranca mejor que el azar al llegar a cada generación? (transferencia hacia adelante)",
            "puntaje normalizado al llegar, sin entrenar en ese juego", "IC95\\% $>0$",
            f"{jump_pass}/{jump_total}: " + ", ".join(jumps) if jump_total else "--",
            verdict_count(jump_pass, jump_total), "E4"),
        row("¿Supera a la práctica actual (cada juego desde cero, mismo presupuesto)?",
            "puntaje normalizado tras entrenar ese juego", "IC95\\% $>1$",
            f"{gain_pass}/{gain_total}: " + "; ".join(gains) if gain_total else "--",
            verdict_count(gain_pass, gain_total), "E4"),
        row("¿Generaliza a juegos nunca entrenados?", "puntaje normalizado del agente final (HeartGold, Negro 2)",
            "IC95\\% $>0$", f"{held_pass}/{held_total}: " + "; ".join(helds) if held_total else "--",
            verdict_count(held_pass, held_total), "E4"),
        row("¿Recuerda los juegos anteriores? (transferencia hacia atrás)",
            "normalizado al final $-$ normalizado justo tras entrenarlo", "IC95\\% no bajo 0",
            f"{forget_pass}/{len(forget_values)}: " + ", ".join(forgets) if forget_values else "--",
            verdict_count(forget_pass, len(forget_values)), "E4"),
    ]


def places_row() -> dict[str, str]:
    """Distinct maps (RAM map id) per episode: closer to progress than screens (GB/GBC/GBA adapters)."""
    passed, total, parts = 0, 0, []
    for stage, game in enumerate(CHAIN[:3]):
        if stage == 0:
            continue
        arms = arms_for({"scratch": lambda s, g=game: baseline_path(g, "scratch", s),
                         "agent": lambda s, st=stage, g=game: E4 / "finetune" / f"seed{s}" / f"after{st}_on_{g}.json"},
                        key="maps")
        if arms is None:
            continue
        point, low, high, _ = hboot(lambda m: m["agent"] - m["scratch"], arms)
        total += 1
        passed += int(low > 0)
        parts.append(f"{TITLE[game]} {ci_text(point, low, high, 1)}")
    return row("¿Llega a más lugares, no solo a más pantallas?",
               "mapas distintos (id de mapa en RAM) por episodio: currículo $-$ desde cero", "IC95\\% $>0$",
               f"{passed}/{total}: " + "; ".join(parts) if total else "--", verdict_count(passed, total), "E4")


def evolution_rows() -> list[dict[str, str]]:
    rows = []
    v1 = load(ART / "e5_battle" / "summary.json")
    c6 = next((c for c in (v1 or {}).get("comparisons", []) if c["id"] == "C6"), None)
    rows.append(row("¿La evolución mejora generación tras generación sin olvidar la primera?",
                    "puntaje contra Greedy en Gen1: U$_2$ $-$ U$_0$", "dif.\\ $>0$, $p_{\\mathrm{Holm}}<0.05$",
                    f"{c6['diff']:+.3f} [{c6['ci'][0]:+.3f}, {c6['ci'][1]:+.3f}], $p_H$={c6['p_holm']:.2g}" if c6 else "--",
                    PENDING if c6 is None else PASS if c6["diff"] > 0 and c6["p_holm"] < 0.05 else FAIL, "E5-combate"))
    v2 = load(ART / "e5_battle" / "v2" / "summary.json")
    fresh = [load(p) for p in sorted((ART / "e5_battle" / "v2").glob("seed*/test.json"))]
    if fresh and c6 is not None:  # the same comparison on battles never used before (indices 3000+)
        from ares_u.battle.paired import bootstrap_mean_ci, sign_flip_p
        diff = (np.mean([t["vs_greedy"]["U2"]["gen1_train"] for t in fresh], axis=0)
                - np.mean([t["vs_greedy"]["U0"]["gen1_train"] for t in fresh], axis=0))
        low, high = bootstrap_mean_ci(diff)
        p = sign_flip_p(diff)
        rows.append(row("¿Ese hallazgo se replica en combates nuevos?",
                        f"la misma diferencia en {len(diff)} combates de test nunca usados", "dif.\\ $>0$, $p<0.05$",
                        f"{diff.mean():+.3f} [{low:+.3f}, {high:+.3f}], $p$={p:.2g}",
                        PASS if diff.mean() > 0 and p < 0.05 else FAIL, "E5-combate v2"))
    comps = [c for c in (v2 or {}).get("comparisons", []) if c["id"] in ("D1", "D2", "D3")]
    source, label = "E5-combate v2", "D1--D3"
    if not comps:
        comps = [c for c in (v1 or {}).get("comparisons", []) if c["id"] in ("C2", "C3", "C4")]
        source, label = "E5-combate v1", "C2--C4"
    passed = sum(1 for c in comps if c["diff"] > 0 and c["p_holm"] < 0.05)
    rows.append(row("¿La población que compite y se fusiona supera a un linaje único con el mismo cómputo?",
                    f"puntaje contra Greedy: unificado $-$ linaje único ({label})", "dif.\\ $>0$, $p_{\\mathrm{Holm}}<0.05$",
                    ", ".join(f"{c['split'].replace('gen', 'G')} {c['diff']:+.3f} ($p_H$={c['p_holm']:.2g})" for c in comps)
                    if comps else "--", verdict_count(passed, len(comps)), source))
    better = total = 0
    nav = load(ART / "e5" / "summary.json") or []
    for record in nav:
        total += 1
        better += int(record["test"]["unified"]["mean"] >= record["test"]["best_proposal"]["mean"])
    v2_tests = [load(p) for p in sorted((ART / "e5_battle" / "v2").glob("seed*/test.json"))]
    for test in v2_tests:
        for g, split in ((1, "gen2"), (2, "gen3")):
            children = test["children"].get(f"v2_gen{g}", {})
            if children:
                total += 1
                better += int(float(np.mean(test["vs_greedy"][f"U{g}v2"][split])) >= max(c["test"] for c in children.values()) - 1e-9)
    rows.append(row("¿Fusionar las propuestas no empeora a la mejor de ellas?",
                    "test: unificado $\\geq$ mejor propuesta individual, por generación", "en la mayoría de las generaciones",
                    f"{better}/{total} generaciones" if total else "--",
                    PENDING if total == 0 else PASS if better > total / 2 else FAIL, "E5"))
    rel = (v2 or {}).get("reliability", {})
    if rel.get("v2", {}).get("mean") is not None:
        r1, r2 = rel["v1"]["mean"], rel["v2"]["mean"]
        rows.append(row("¿La selección elige de verdad a los mejores? (medir la medición)",
                        "Spearman entre ranking de validación y puntaje de test de los hijos", "media $>0.5$",
                        f"v1 (torneo, 200/par): {r1:.2f}; v2 (panel, $10^4$ pareados): {r2:.2f}",
                        PASS if r2 > 0.5 else FAIL, "E5-combate v2"))
    else:
        rows.append(row("¿La selección elige de verdad a los mejores? (medir la medición)",
                        "Spearman entre ranking de validación y puntaje de test de los hijos", "media $>0.5$", "--",
                        PENDING, "E5-combate v2"))
    return rows


def place_novelty_rows() -> list[dict[str, str]]:
    rows = []
    variants = (("", "E6", "¿Una señal de píxeles (el fundido al cambiar de lugar) lo hace llegar a más lugares?",
                 "coef.\\ 1"),
                ("c50", "E6b", "¿Y si esa señal pesa la mitad de la recompensa? (coef.\\ fijado con los registros de entrenamiento)",
                 "coef.\\ 50"))
    for tag, source, question, coef in variants:
        summary = load(ART / "e6_place" / tag / "summary.json") if tag else load(ART / "e6_place" / "summary.json")
        games = (summary or {}).get("games", [])
        text = "; ".join(f"{TITLE[g['game']]} {ci_text(g['maps_diff'][0], g['maps_diff'][1], g['maps_diff'][2], 1)}"
                         for g in games)
        passed = sum(1 for g in games if g["pass"])
        rows.append(row(question, f"mapas distintos por episodio: novedad de lugar ({coef}) $-$ desde cero (RAM solo "
                        "para medir)", "IC95\\% $>0$ en $\\geq 2$ de 3 juegos",
                        f"{passed}/{len(games)}: {text}" if games else "--",
                        PENDING if not games else PASS if passed >= 2 else FAIL, source))
    # Reward-hacking watch: menu buttons (START + A) and screens, E6b vs scratch, mean over seeds.
    parts, hacked, total = [], 0, 0
    for game in ("rojo", "cristal", "emerald"):
        base = [load(baseline_path(game, "scratch", s)) for s in range(3)]
        new = [load(ART / "e6_place" / "c50" / game / f"seed{s}" / "eval_place.json") for s in range(3)]
        if any(x is None for x in base + new):
            continue
        menu_base = float(np.mean([b["action_hist"][7] + b["action_hist"][5] for b in base]))
        menu_new = float(np.mean([n["action_hist"][7] + n["action_hist"][5] for n in new]))
        screens = float(np.mean([n["screens_mean"] for n in new]) / np.mean([b["screens_mean"] for b in base]))
        total += 1
        hacked += int(menu_new > 2 * menu_base and screens < 0.9)
        parts.append(f"{TITLE[game]} {100 * menu_base:.0f}\\%$\\to${100 * menu_new:.0f}\\%")
    rows.append(row("¿La señal se puede explotar? (vigilancia de \\emph{reward hacking})",
                    "uso de START+A y pantallas: E6b frente a desde cero", "sin el doble de menús ni $<90\\%$ de pantallas",
                    f"explotada en {hacked}/{total}: " + ", ".join(parts) if total else "--",
                    PENDING if total == 0 else FAIL if hacked else PASS, "E6b"))
    return rows


def pixel_kb_rows() -> list[dict[str, str]]:
    """Pixel-only agent (screen in, buttons out; RAM only for the referee): KB transfer on T1 and T2."""
    import math

    from scipy.stats import wilcoxon

    from scripts import pixel_transfer as px

    rows = []
    folder = ROOT / "artifacts" / "pixel" / "transfer" / "x2"
    empty = px.load("x2", "empty") if (folder / "empty").exists() else {}
    specs = (("chain", None, "¿La base de conocimiento acumulada juego a juego (Rojo$\\to\\dots\\to$Negro 2) acelera el siguiente? (solo píxeles)"),
             ("chain", ("platino", "heartgold", "negro", "negro2"),
              "¿Y en los juegos de DS, no usados para diseñar el agente?"),
             ("loo", None, "¿Sirve fusionar lo aprendido en los otros 7 juegos por separado?"),
             ("lap2", None, "¿Una segunda vuelta por la saga, con todo lo aprendido, sigue siendo mejor que partir vacío?"),
             ("lap2|chain", None, "¿La segunda vuelta mejora sobre la primera (más experiencia, mejor)?"))
    for spec, games, question in specs:
        cond, _, base_cond = spec.partition("|")
        base = px.load("x2", base_cond) if base_cond and (folder / base_cond).exists() else empty
        treat = px.load("x2", cond) if (folder / cond).exists() else {}
        logs = [math.log(px.censored(treat[k]) / px.censored(base[k])) for k in treat
                if k in base and (games is None or k[0] in games)]
        nz = [d for d in logs if d != 0.0]
        metric = "fotogramas desde el encendido hasta el primer paso en el mundo (T1), pareado juego$\\times$semilla"
        crit = "razón mediana $<1$, Wilcoxon $p<0.05$"
        if len(nz) < 6:
            rows.append(row(question, metric, crit, "--", PENDING, "P-T1"))
            continue
        p = float(wilcoxon(nz).pvalue)
        ratio = math.exp(sorted(logs)[len(logs) // 2])
        result = (f"{sum(d < 0 for d in logs)} más rápidos / {sum(d > 0 for d in logs)} más lentos de {len(logs)}; "
                  f"razón {ratio:.2f}; $p$={p:.2g}")
        rows.append(row(question, metric, crit, result, PASS if ratio < 1 and p < 0.05 else FAIL, "P-T1"))
        rows[-1]["cells"] = f"{sum(d < 0 for d in logs)} / {sum(d > 0 for d in logs)} & {ratio:.2f} & {p:.2g}"
    t2 = load(ROOT / "artifacts" / "pixel" / "transfer" / "t2x" / "report.json")
    question = "¿Lo explorado en juegos anteriores lo hace explorar más en el siguiente? (solo píxeles)"
    metric = "casillas distintas visitadas (T2), cadena $-$ solo la KB propia, mismo estado inicial"
    crit = "razón mediana $>1$, Wilcoxon $p<0.05$"
    if not t2:
        rows.append(row(question, metric, crit, "--", PENDING, "P-T2"))
    else:
        m = t2["tiles"]
        rows.append(row(question, metric, crit,
                        f"{m['better']} mejor / {m['worse']} peor de {m['pairs']}; razón {m['median_ratio']:.2f}; "
                        f"$p$={m['wilcoxon_p']:.2g}",
                        PASS if m["median_ratio"] > 1 and m["wilcoxon_p"] < 0.05 else FAIL, "P-T2"))
        rows[-1]["cells"] = f"{m['better']} / {m['worse']} & {m['median_ratio']:.2f} & {m['wilcoxon_p']:.2g}"
    return rows


def t3_rows() -> list[dict[str, str]]:
    """T3 (battle from checkpoints, scripts/pixel_t3.py): paired primary score per checkpoint x seed, sign test."""
    rep = load(ROOT / "artifacts" / "pixel" / "t3" / "report.json")
    specs = (("empty|chain", "¿Combate mejor en un juego nuevo con lo aprendido en los anteriores? (solo píxeles)"),
             ("ppo|empty", "¿Nuestro agente combate mejor que PPO (CNN entrenada en 5 juegos)?"),
             ("mash_a|empty", "¿Nuestro agente combate mejor que la heurística \\emph{siempre A}?"),
             ("ppo|ppo_ft|vistos", "¿Entrenar la red para combatir (PPO desde píxeles) mejora en los puntos de entrenamiento?"),
             ("ppo|ppo_ft|no vistos", "¿Y en puntos de juegos no usados en ese entrenamiento (Esmeralda, Platino, Negro)?"),
             ("ppo|ppo_ft2|DS no vistos", "¿Una 2.ª ronda (recompensa auditada, + Esmeralda) generaliza a la DS no vista (Platino, Negro)?"))
    rows = []
    for key, question in specs:
        metric = "puntaje primario por punto de control (CP-B: gana y cuán rápido; CP-A: combates superados), pareado"
        crit = "más pares mejores que peores, test de signos $p<0.05$"
        c = (rep or {}).get(key)
        if not c:
            rows.append(row(question, metric, crit, "--", PENDING, "T3"))
            continue
        ok = c["better"] > c["worse"] and c["p"] < 0.05
        rows.append(row(question, metric, crit, f"{c['better']} mejor / {c['worse']} peor de {c['n']}; $p$={c['p']:.2g}",
                        PASS if ok else FAIL, "T3"))
    return rows


def build() -> list[dict[str, str]]:
    rows = [metric_validity(), *battle_rows(), cross_console(), *curriculum_rows(), places_row(), *place_novelty_rows(),
            *evolution_rows(), *pixel_kb_rows(), *t3_rows()]
    rows.append(row("¿Termina el juego?", "medallas obtenidas", "$\\geq 1$ medalla", "0 (no se persigue la historia)",
                    FAIL, "--"))
    return rows


SYMBOL = {PASS: "\\textcolor{green!50!black}{$\\checkmark$}", FAIL: "\\textcolor{red!70!black}{$\\times$}",
          PARTIAL: "\\textcolor{orange!80!black}{parcial}", PENDING: "\\textcolor{gray}{pend.}"}
MD = {PASS: "✔", FAIL: "✘", PARTIAL: "◐", PENDING: "…"}


def pixel_numbers() -> dict[str, str]:
    """LaTeX macros (``\\Px...``) for the pixel-only experiments, so the report never hand-types a number."""
    import glob
    import math

    from scipy.stats import wilcoxon

    from scripts import pixel_transfer as px

    out: dict[str, str] = {}

    def paired(name: str, logs: list[float], lower_is_better: bool) -> None:
        nz = [d for d in logs if d != 0.0]
        if len(nz) < 6:
            return
        better = sum(d < 0 for d in logs) if lower_is_better else sum(d > 0 for d in logs)
        worse = sum(d > 0 for d in logs) if lower_is_better else sum(d < 0 for d in logs)
        out[f"{name}N"] = str(len(logs))
        out[f"{name}Better"] = str(better)
        out[f"{name}Worse"] = str(worse)
        out[f"{name}Ratio"] = f"{math.exp(sorted(logs)[len(logs) // 2]):.2f}"
        out[f"{name}P"] = f"{float(wilcoxon(nz).pvalue):.2g}".replace("e-0", "\\times10^{-") + (
            "}" if "e-0" in f"{float(wilcoxon(nz).pvalue):.2g}" else "")

    def t1(tag: str, cond: str, keep: Callable[[tuple[str, int]], bool] = lambda k: True) -> list[float]:
        base = ROOT / "artifacts" / "pixel" / "transfer" / tag
        if not (base / cond).exists() or not (base / "empty").exists():
            return []
        e, t = px.load(tag, "empty"), px.load(tag, cond)
        return [math.log(px.censored(t[k]) / px.censored(e[k])) for k in t if k in e and keep(k)]

    nds = ("platino", "heartgold", "negro", "negro2")
    paired("PxXoneLoo", t1("x1", "loo"), True)
    paired("PxChain", t1("x2", "chain"), True)
    paired("PxChainDs", t1("x2", "chain", lambda k: k[0] in nds), True)
    paired("PxChainLate", t1("x2", "chain", lambda k: k[1] >= 5), True)
    paired("PxLoo", t1("x2", "loo"), True)
    paired("PxLapTwo", t1("x2", "lap2"), True)
    lap1, lap2 = px.load("x2", "chain"), px.load("x2", "lap2")
    paired("PxLapTwoVsOne", [math.log(px.censored(lap2[k]) / px.censored(lap1[k])) for k in lap2 if k in lap1], True)
    t2dir = ROOT / "artifacts" / "pixel" / "transfer" / "t2x"
    for cond, name in (("chain", "PxTtwo"), ("novalues", "PxTtwoNoVal"), ("onlyvalues", "PxTtwoOnlyVal")):
        rep = load(t2dir / ("report.json" if cond == "chain" else f"report_{cond}.json"))
        if rep:
            m = rep["tiles"]
            out.update({f"{name}N": str(m["pairs"]), f"{name}Better": str(m["better"]), f"{name}Worse": str(m["worse"]),
                        f"{name}Ratio": f"{m['median_ratio']:.2f}", f"{name}P": f"{m['wilcoxon_p']:.2g}"})
    # share of agent steps spent walking ("field" context) during T2, own KB vs chain KB, GB/GBA games
    for cond, name in (("own", "PxFieldOwn"), ("chain", "PxFieldChain")):
        field = total = 0
        for path in glob.glob(str(t2dir / cond / "*_s*.json")):
            if path.endswith("_kb.json") or path.endswith("_kb_in.json"):
                continue
            res = json.loads(Path(path).read_text(encoding="utf-8"))
            if res["game"] in nds or res["game"] == "rojo":
                continue
            for ctx, counts in (res.get("outcome_counts") or {}).items():
                n = sum(counts.values())
                total += n
                field += n if ctx == "field" else 0
        if total:
            out[name] = f"{100 * field / total:.0f}"
    return out


def main() -> None:
    rows = build()
    macros = pixel_numbers()
    generated_dir = ROOT / "informe" / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    (generated_dir / "numbers_pixel.tex").write_text(
        "% Generated by scripts/ares_u_scorecard.py -- do not edit by hand.\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())), encoding="utf-8")
    (ART / "scorecard.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    md = ["# Tablero de veredictos", "", "| | Pregunta | Métrica | Criterio | Resultado | Fuente |", "|---|---|---|---|---|---|"]
    md += [f"| {MD[r['verdict']]} | {r['question']} | {r['metric']} | {r['criterion']} | {r['result']} | {r['source']} |"
           for r in rows]
    (ART / "scorecard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    tex = ["\\begin{tabular}{@{}cL{0.27\\textwidth}L{0.33\\textwidth}L{0.34\\textwidth}@{}}",
           "\\toprule", " & Pregunta (experimento) & Métrica y criterio de éxito & Resultado (IC 95\\%) \\\\", "\\midrule"]
    tex += [f"{SYMBOL[r['verdict']]} & {r['question']} ({r['source']}) & {r['metric']}; \\textbf{{{r['criterion']}}} & "
            f"{r['result']} \\\\" for r in rows]
    tex += ["\\bottomrule", "\\end{tabular}"]
    generated = ROOT / "informe" / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    (generated / "tab_score.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    compact = ["\\begin{tabular}{@{}cL{0.47\\textwidth}L{0.45\\textwidth}@{}}", "\\toprule",
               " & Pregunta (experimento; criterio fijado antes de correr) & Resultado \\\\", "\\midrule"]
    secondary = ("¿Una señal de píxeles", "¿Y si esa señal", "¿Ese hallazgo se replica", "¿La selección elige")
    compact += [f"{SYMBOL[r['verdict']]} & {r['question']} ({r['source']}; {r['criterion']}) & {r['result']} \\\\"
                for r in rows if not r["question"].startswith(secondary)]  # full table: tab_score.tex / repository
    compact += ["\\bottomrule", "\\end{tabular}"]
    (generated / "tab_score_compact.tex").write_text("\n".join(compact) + "\n", encoding="utf-8")
    per = 8  # slides: verdict, question and result only, 7 rows per table (two tables per slide)
    for suffix, start in zip("abcd", range(0, len(rows), per)):
        part = rows[start:start + per]
        lines = ["\\begin{tabular}{@{}cL{0.38\\textwidth}L{0.43\\textwidth}l@{}}", "\\toprule",
                 " & Pregunta & Resultado (IC 95\\%) & Exp. \\\\", "\\midrule"]
        lines += [f"{SYMBOL[r['verdict']]} & {r['question']} & {r['result']} & {r['source']} \\\\" for r in part]
        lines += ["\\bottomrule", "\\end{tabular}"]
        (generated / f"tab_score_{suffix}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    labels = ("Cadena, 8 juegos (T1)", "Cadena, DS no vistos (T1)", "Fusión de los otros 7 (T1)",
              "Vuelta 2 vs vacía (T1)", "Vuelta 2 vs vuelta 1 (T1)", "Cadena, exploración (T2)")
    pixel = [r for r in rows if r["source"].startswith("P-")]
    lines = ["\\begin{tabular}{@{}clccc@{}}", "\\toprule",
             " & Condición & mejor / peor & razón & $p$ \\\\", "\\midrule"]
    lines += [f"{SYMBOL[r['verdict']]} & {label} & {r.get('cells', '-- & -- & --')} \\\\" for label, r in zip(labels, pixel)]
    lines += ["\\bottomrule", "\\end{tabular}"]
    (generated / "tab_pixel.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    counts = {key: sum(1 for r in rows if r["verdict"] == key) for key in (PASS, FAIL, PARTIAL, PENDING)}
    print(ART / "scorecard.md", counts)


if __name__ == "__main__":
    main()
