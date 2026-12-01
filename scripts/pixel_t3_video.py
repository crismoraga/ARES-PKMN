"""Battle demo video: per checkpoint, a 2x2 grid with four techniques fighting from the same savestate and seed,
replayed exactly from each episode's button log (scripts/pixel_t3.py results).

    .venv/Scripts/python.exe scripts/pixel_t3_video.py --seed 0 --out artifacts/pixel/t3/battles.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.pixel_t3 import CHECKPOINTS, OUT, start  # noqa: E402

LANES = (("mash_a", "Heurística: siempre A", (120, 120, 120)), ("ppo", "PPO sin ajustar (E4)", (46, 134, 193)),
         ("ppo_ft", "PPO ENTRENADO para combatir (píxeles)", (27, 79, 138)),
         ("chain", "Nuestro agente CON conocimiento de juegos anteriores", (192, 57, 43)))
TITLE = {"rojo": "Pokémon Rojo (GB)", "cristal": "Pokémon Cristal (GBC)", "firered": "Pokémon Rojo Fuego (GBA)",
         "emerald": "Pokémon Esmeralda (GBA)", "platino": "Pokémon Platino (DS)", "negro": "Pokémon Negro (DS)"}
KIND = {"A": "combate salvaje y luego juego libre", "B": "combate contra entrenador/rival (no se puede huir)"}
OUTCOME = {"won": "GANÓ", "lost": "PERDIÓ", "fled_or_caught": "huyó o capturó", "open": "sin decidir", "none": "-"}


def replay(res: dict[str, Any], every: int, until: int) -> list[NDArray[np.uint8]]:
    env, _ = start(res["checkpoint_id"], int(res["seed"]))
    frames, next_at = [env.observe()], every
    try:
        for entry in res["log"]:
            if env.frame_count >= until:
                break
            env.apply(entry)
            while env.frame_count >= next_at:
                frames.append(env.observe())
                next_at += every
    finally:
        try:
            env.close()
        except PermissionError:
            pass
    return frames


def main(argv: list[str] | None = None) -> int:
    from PIL import Image, ImageDraw, ImageFont

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cps", nargs="+", default=[c for c in CHECKPOINTS])
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--max-frames", type=int, default=7200)
    ap.add_argument("--out", default=str(OUT / "battles.mp4"))
    args = ap.parse_args(argv)
    W, H = 1600, 900
    try:
        f_big = ImageFont.truetype("arialbd.ttf", 30)
        f_mid = ImageFont.truetype("arialbd.ttf", 20)
        f_small = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        f_big = f_mid = f_small = ImageFont.load_default()  # type: ignore[assignment]
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                             f"{W}x{H}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                             "-crf", "21", args.out], stdin=subprocess.PIPE)
    assert proc.stdin is not None
    speed = args.every * args.fps / 60

    def card(lines: list[tuple[str, Any, tuple[int, int, int]]], seconds: float) -> None:
        img = Image.new("RGB", (W, H), (16, 18, 26))
        d = ImageDraw.Draw(img)
        y = H // 2 - 40 * len(lines)
        for text, font, color in lines:
            d.text(((W - d.textlength(text, font=font)) / 2, y), text, fill=color, font=font)
            y += 70
        for _ in range(int(seconds * args.fps)):
            proc.stdin.write(img.tobytes())  # type: ignore[union-attr]

    card([("ARES-U: combate desde puntos de control", f_big, (255, 255, 255)),
          ("El primer Pokémon ya está en el equipo: misma partida guardada para todas las técnicas", f_small, (210, 210, 210)),
          ("Todas ven solo la pantalla y oprimen botones; la RAM solo la lee el árbitro que puntúa", f_small, (210, 210, 210)),
          (f"Velocidad x{speed:.0f}", f_mid, (250, 210, 60))], 5)
    for cp in args.cps:
        game = CHECKPOINTS[cp][0]
        runs = {}
        for key, _, _ in LANES:
            path = OUT / key / f"{cp}_s{args.seed}.json"
            if path.exists():
                runs[key] = json.loads(path.read_text(encoding="utf-8"))
        if len(runs) < 2:
            continue
        ends = [r["cp_end_at"] or r["frames"] for r in runs.values()]
        until = min(args.max_frames, max(ends) + 600)
        card([(TITLE[game], f_big, (255, 255, 255)), (f"Punto de control {cp[-1]}: {KIND[cp[-1]]}", f_mid, (250, 210, 60)),
              ("Misma partida guardada y semilla para las 4 técnicas; resultado de 10 semillas en las diapositivas", f_small, (210, 210, 210))], 2.5)
        frames = {k: replay(r, args.every, until) for k, r in runs.items()}
        n = max(len(v) for v in frames.values())
        cw, ch = (W - 30) // 2, (H - 90) // 2
        for i in range(n + args.fps):
            img = Image.new("RGB", (W, H), (16, 18, 26))
            d = ImageDraw.Draw(img)
            d.text((14, 8), f"{TITLE[game]}   punto {cp[-1]}   semilla {args.seed} (ilustrativa)   x{speed:.0f}", fill=(230, 230, 230), font=f_mid)
            for slot, (key, label, color) in enumerate(LANES):
                if key not in runs:
                    continue
                x0, y0 = 10 + (slot % 2) * (cw + 10), 40 + (slot // 2) * (ch + 10)
                fr = frames[key][min(i, len(frames[key]) - 1)]
                if fr.shape[0] > 300:
                    fr = fr[:192]  # DS: the battle is on the top screen
                im = Image.fromarray(fr)
                sc = min((cw - 10) / im.width, (ch - 70) / im.height)
                im = im.resize((int(im.width * sc), int(im.height * sc)), Image.Resampling.NEAREST)
                d.rectangle((x0, y0, x0 + cw, y0 + 30), fill=color)
                d.text((x0 + 8, y0 + 5), label, fill=(255, 255, 255), font=f_mid)
                img.paste(im, (x0 + (cw - im.width) // 2, y0 + 34))
                r = runs[key]
                f_now = min(i * args.every, r["frames"])
                tl = [t for t in r["timeline"] if t[0] <= f_now]
                last = tl[-1] if tl else [0, 0, 0, 0, 1.0]
                status = f"combates {int(last[1])}   capturas {int(last[3])}   PS equipo {last[4]:.0%}"
                d.text((x0 + 8, y0 + ch - 30), status, fill=(230, 230, 230), font=f_small)
                end = r["cp_end_at"]
                if end is not None and f_now >= end:
                    out = OUTCOME.get(r["cp_outcome"], r["cp_outcome"])
                    col = (250, 210, 60) if r["cp_outcome"] == "won" else (230, 90, 90)
                    d.rectangle((x0 + cw - 330, y0 + ch - 34, x0 + cw - 4, y0 + ch - 4), fill=col)
                    d.text((x0 + cw - 322, y0 + ch - 30), f"{out} en {end / 60:.0f} s de juego", fill=(20, 20, 20), font=f_mid)
            proc.stdin.write(img.tobytes())
        print("done", cp, flush=True)
    rep = OUT / "report.json"
    if rep.exists():
        summ = json.loads(rep.read_text(encoding="utf-8"))
        elo = sorted(summ.get("elo", {}).items(), key=lambda t: -t[1])
        names = {"random": "azar", "mash_a": "siempre A", "ppo": "PPO (E4)", "ppo_ft": "PPO entrenado", "empty": "agente sin KB", "chain": "agente con KB previa"}
        card([("Resultado en 10 semillas × 9 puntos de control (Elo por duelos)", f_big, (255, 255, 255))]
             + [(f"{names.get(a, a)}: {v:.0f}", f_mid, (250, 210, 60)) for a, v in elo], 7)
    proc.stdin.close()
    proc.wait()
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
