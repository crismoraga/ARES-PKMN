"""Tour of the saga (Rojo -> Negro 2) for the presentation: the same pixel-only agent, per game, with an empty KB
(left) and with the KB accumulated on the previous games of the curriculum (right), in one continuous episode:
power-on -> first steps in the world (T1) -> free exploration until the same frame budget.

The right lane never played the game on screen: its KB comes only from earlier games (x2 chain). Per game the seed
shown is the *representative* one (its T1 ratio is the closest to that game's median ratio over 10 seeds), not the
best one, and the 10-seed result is printed on screen. Every episode is a button log replayed bit-exactly.

    .venv/Scripts/python.exe scripts/pixel_tour.py run --workers 14      # episodes -> artifacts/pixel/tour/
    .venv/Scripts/python.exe scripts/pixel_tour.py video --out artifacts/pixel/tour/tour.mp4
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
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import pixel_transfer as px  # noqa: E402

CURRICULUM = px.CURRICULUM
TITLE = {"rojo": "Pokémon Rojo (Game Boy, Gen 1)", "cristal": "Pokémon Cristal (Game Boy Color, Gen 2)",
         "firered": "Pokémon Rojo Fuego (GBA, Gen 3)", "emerald": "Pokémon Esmeralda (GBA, Gen 3)",
         "platino": "Pokémon Platino (Nintendo DS, Gen 4)", "heartgold": "Pokémon HeartGold (Nintendo DS, Gen 4)",
         "negro": "Pokémon Negro (Nintendo DS, Gen 5)", "negro2": "Pokémon Negro 2 (Nintendo DS, Gen 5)"}
SHORT = {"rojo": "Rojo", "cristal": "Cristal", "firered": "Rojo Fuego", "emerald": "Esmeralda", "platino": "Platino",
         "heartgold": "HeartGold", "negro": "Negro", "negro2": "Negro 2"}
BUDGET = {"gb": 60_000, "gbc": 60_000, "gba": 60_000, "nds": 40_000}
OUT = ROOT / "artifacts" / "pixel" / "tour"
X2 = ROOT / "artifacts" / "pixel" / "transfer" / "x2"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
TIMELINE_EVERY = 100  # frames between timeline samples (= video frames)


def chain_kb(game: str, seed: int) -> Path | None:
    i = CURRICULUM.index(game)
    if i == 0:
        return None
    prev = CURRICULUM[i - 1]
    path = X2 / ("empty" if i == 1 else "chain") / f"{prev}_s{seed}_kb.json"
    return path if path.exists() else None


def representative_seeds() -> dict[str, int]:
    """Per game, the seed whose chain/empty T1 frame ratio is closest (in log) to the game's median ratio."""
    e, c = px.load("x2", "empty"), px.load("x2", "chain")
    out: dict[str, int] = {}
    for game in CURRICULUM:
        if game == "rojo":
            ratios = {s: 0.0 for (g, s) in e if g == game}
            med = 0.0
        else:
            ratios = {s: math.log(px.censored(c[(g, s)]) / px.censored(e[(g, s)])) for (g, s) in c
                      if g == game and (g, s) in e}
            med = float(np.median(list(ratios.values())))
        out[game] = min(sorted(ratios), key=lambda s: abs(ratios[s] - med))
    return out


def game_stats(game: str) -> dict[str, Any]:
    e, c = px.load("x2", "empty"), px.load("x2", "chain")
    seeds = sorted(s for (g, s) in c if g == game and (g, s) in e)
    if not seeds:
        return {}
    a = [px.censored(e[(game, s)]) for s in seeds]
    b = [px.censored(c[(game, s)]) for s in seeds]
    return {"n": len(seeds), "faster": sum(y < x for x, y in zip(a, b)),
            "ok_empty": sum(bool(e[(game, s)]["success"]) for s in seeds),
            "ok_chain": sum(bool(c[(game, s)]["success"]) for s in seeds),
            "ratio": math.exp(float(np.median([math.log(y / x) for x, y in zip(a, b)])))}


# ----------------------------------------------------------------------------- one continuous episode

def cmd_episode(args: argparse.Namespace) -> int:
    from ares_u.pixel.agent import AGENT_VERSION, PixelAgent
    from ares_u.pixel.env import PixelEnv, referee_handle
    from ares_u.pixel.kb import KnowledgeBase
    from ares_u.pixel.record import manifest_from_env
    from ares_u.pixel.task_t2 import T2Meter
    from ares_u.pixel.tasks import AgentView
    from scripts.pixel_demo import Race

    kb_path = None if args.kb == "none" else Path(args.kb)
    kb = KnowledgeBase.empty() if kb_path is None else KnowledgeBase.load(kb_path)
    env = PixelEnv(args.game, seed=args.seed)
    try:
        agent = PixelAgent(kb, env.console, args.seed, learn=True, transfer="bounded")
        view = AgentView(env)
        race, meter = Race(args.game), T2Meter(start_frame=0)
        budget = BUDGET[env.console]
        timeline: list[list[int]] = []
        next_at = 0

        def poll() -> None:
            nonlocal next_at
            race.poll(env)
            try:
                snap = race.referee.snapshot(referee_handle(env))
            except Exception:
                snap = None
            meter.update(env.frame_count, snap)
            while env.frame_count >= next_at:
                timeline.append([next_at, len(meter.tiles), len(meter.maps), int(race.success_at is not None)])
                next_at += TIMELINE_EVERY

        poll()
        while env.frame_count < budget:
            agent.step(view)
            poll()
        manifest = manifest_from_env(env, AGENT_VERSION)
        res = {"game": args.game, "seed": args.seed, "cond": args.cond, "kb_in": str(kb_path) if kb_path else None,
               "kb_in_sha": kb.sha256(), "kb_games": list(dict.fromkeys(str(p["game"]) for p in kb.provenance)),
               "first_steps_at": race.success_at, "tiles": len(meter.tiles), "maps": len(meter.maps),
               "battles": meter.battles, "frames": env.frame_count, "timeline": timeline, "manifest": manifest}
    finally:
        env.close()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("game", "seed", "cond", "first_steps_at", "tiles", "maps")}), flush=True)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    seeds = representative_seeds()
    (OUT / "seeds.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "seeds.json").write_text(json.dumps(seeds), encoding="utf-8")
    jobs: list[tuple[str, int, str, Path | None]] = []
    for game in CURRICULUM:
        s = seeds[game]
        jobs.append((game, s, "empty", None))
        if game != "rojo":
            jobs.append((game, s, "chain", chain_kb(game, s)))

    def one(job: tuple[str, int, str, Path | None]) -> None:
        game, s, cond, kb = job
        out = OUT / f"{game}_s{s}_{cond}.json"
        if out.exists():
            return
        log = out.with_suffix(".log")
        with log.open("w", encoding="utf-8") as fh:
            subprocess.run([PY, str(Path(__file__)), "episode", "--game", game, "--seed", str(s), "--cond", cond,
                            "--kb", str(kb) if kb else "none", "--out", str(out)], cwd=ROOT, stdout=fh,
                           stderr=subprocess.STDOUT, check=False)
        print(f"[{'done' if out.exists() else 'FAIL'}] {game} s{s} {cond}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, jobs))
    return 0


# ----------------------------------------------------------------------------- video

def replay(res: dict[str, Any]) -> list[NDArray[np.uint8]]:
    from ares_u.pixel.env import PixelEnv

    m = res["manifest"]
    env = PixelEnv(res["game"], seed=int(m.get("seed", res["seed"])))
    frames, next_at = [env.observe()], TIMELINE_EVERY
    try:
        for entry in m["log"]:
            env.apply(entry)
            while env.frame_count >= next_at:
                frames.append(env.observe())
                next_at += TIMELINE_EVERY
    finally:
        env.close()
    return frames


def cmd_video(args: argparse.Namespace) -> int:
    from PIL import Image, ImageDraw, ImageFont

    seeds = json.loads((OUT / "seeds.json").read_text(encoding="utf-8"))
    W, H = 1600, 900
    try:
        f_big = ImageFont.truetype("arialbd.ttf", 34)
        f_mid = ImageFont.truetype("arialbd.ttf", 24)
        f_small = ImageFont.truetype("arial.ttf", 21)
    except OSError:
        f_big = f_mid = f_small = ImageFont.load_default()  # type: ignore[assignment]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", args.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    speed = TIMELINE_EVERY * args.fps / 60

    def card(lines: list[tuple[str, Any, tuple[int, int, int]]], seconds: float) -> None:
        img = Image.new("RGB", (W, H), (16, 18, 26))
        d = ImageDraw.Draw(img)
        y = H // 2 - 40 * len(lines)
        for text, font, color in lines:
            w = d.textlength(text, font=font)
            d.text(((W - w) / 2, y), text, fill=color, font=font)
            y += 80
        for _ in range(int(seconds * args.fps)):
            proc.stdin.write(img.tobytes())  # type: ignore[union-attr]

    card([("ARES-U: un mismo agente, ocho juegos, cinco generaciones", f_big, (255, 255, 255)),
          ("Solo ve la pantalla y solo oprime botones. La RAM la lee un árbitro que el agente no ve.", f_small, (200, 200, 200)),
          ("Izquierda: SIN conocimiento previo   |   Derecha: CON lo aprendido en los juegos anteriores", f_mid, (250, 210, 60)),
          (f"Mismo agente, misma semilla, mismo presupuesto. Velocidad x{speed:.0f}.", f_small, (200, 200, 200))], 6)
    for game in args.games:
        s = int(seeds[game])
        left = json.loads((OUT / f"{game}_s{s}_empty.json").read_text(encoding="utf-8"))
        right_path = OUT / f"{game}_s{s}_chain.json"
        right = json.loads(right_path.read_text(encoding="utf-8")) if right_path.exists() else None
        st = game_stats(game)
        learned = right["kb_games"] if right else []
        sub = ("Primer juego: aprende desde cero (no hay juegos anteriores)" if right is None else
               f"El agente de la derecha NUNCA jugó {SHORT[game]}. Aprendió en: " + " → ".join(SHORT[g] for g in learned))
        card([(TITLE[game], f_big, (255, 255, 255)), (sub, f_small, (250, 210, 60)),
              ("Meta: primeros pasos en el mundo, luego explorar con el mismo presupuesto", f_small, (200, 200, 200))], 3)
        print(f"replaying {game} s{s}...", flush=True)
        lanes = [("SIN conocimiento previo", left, replay(left), (40, 120, 200))]
        if right is not None:
            lanes.append(("CON conocimiento de juegos anteriores", right, replay(right), (200, 60, 40)))
        n = max(len(lane[2]) for lane in lanes)
        pw = (W - 60) // 2
        for i in range(n + args.fps * 2):
            img = Image.new("RGB", (W, H), (16, 18, 26))
            d = ImageDraw.Draw(img)
            d.text((20, 12), f"{TITLE[game]}   semilla {s} (representativa)   x{speed:.0f}", fill=(220, 220, 220), font=f_mid)
            for k, (name, res, frames, color) in enumerate(lanes):
                x0 = 20 + k * (pw + 20) if len(lanes) == 2 else (W - pw) // 2
                j = min(i, len(frames) - 1)
                fr = Image.fromarray(frames[j])
                scale = min(pw / fr.width, 560 / fr.height)
                fr = fr.resize((int(fr.width * scale), int(fr.height * scale)), Image.Resampling.NEAREST)
                d.rectangle((x0, 56, x0 + pw, 100), fill=color)
                d.text((x0 + 12, 63), name, fill=(255, 255, 255), font=f_mid)
                img.paste(fr, (x0 + (pw - fr.width) // 2, 108))
                tl = res["timeline"][min(j, len(res["timeline"]) - 1)]
                y = 108 + 560 + 10
                d.text((x0 + 12, y), f"fotograma {tl[0]:,}   casillas visitadas {tl[1]}   mapas {tl[2]}",
                       fill=(235, 235, 235), font=f_small)
                fs = res["first_steps_at"]
                if fs is not None and tl[0] >= fs:
                    d.rectangle((x0, y + 34, x0 + pw, y + 76), fill=(250, 210, 60))
                    d.text((x0 + 12, y + 41), f"¡En el mundo! primeros pasos en el fotograma {fs:,}",
                           fill=(20, 20, 20), font=f_mid)
                elif tl[0] >= res["frames"] - TIMELINE_EVERY and fs is None:
                    d.text((x0 + 12, y + 41), "no llegó al mundo en el presupuesto", fill=(255, 120, 120), font=f_mid)
            if st:
                d.text((20, H - 40), f"En 10 semillas de {SHORT[game]}: con conocimiento previo fue más rápido en "
                       f"{st['faster']}/{st['n']}; llegó al mundo {st['ok_chain']}/{st['n']} vs {st['ok_empty']}/{st['n']} "
                       f"sin él; razón mediana de fotogramas {st['ratio']:.2f}", fill=(250, 210, 60), font=f_small)
            proc.stdin.write(img.tobytes())
    card([("Resumen (8 juegos × 10 semillas, árbitro externo)", f_big, (255, 255, 255)),
          ("Con lo aprendido en juegos anteriores llega al mundo antes: 41 vs 20 pares, razón 0,88, p = 0,004", f_mid, (250, 210, 60)),
          ("También en los juegos de DS, que no se usaron para diseñar el agente (p = 0,038)", f_mid, (250, 210, 60)),
          ("Explorar el mundo no mejora con lo heredado: la conducta en el mundo es propia de cada juego", f_small, (200, 200, 200)),
          ("Cada episodio se regenera bit a bit desde su registro de botones", f_small, (200, 200, 200))], 8)
    proc.stdin.close()
    proc.wait()
    print("wrote", args.out)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("episode")
    e.add_argument("--game", required=True)
    e.add_argument("--seed", type=int, required=True)
    e.add_argument("--cond", required=True)
    e.add_argument("--kb", default="none")
    e.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=14)
    v = sub.add_parser("video")
    v.add_argument("--games", nargs="+", default=list(CURRICULUM))
    v.add_argument("--fps", type=int, default=30)
    v.add_argument("--out", default=str(OUT / "tour.mp4"))
    args = ap.parse_args(argv)
    return {"episode": cmd_episode, "run": cmd_run, "video": cmd_video}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
