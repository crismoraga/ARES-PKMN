"""Final demo video (selected examples, labelled): one part per result claim.

  1. Transfers what it learned to games it never played (Esmeralda and Negro races).
  2. Explores better than random buttons (Rojo, same savestate, tiles visited).
  3. Knows what does not work against what (type-immunity errors, unseen Gen 3 species; chart).
  4. Wins battles (pixel battle network from savestates).

    .venv/Scripts/python.exe scripts/demo_final.py   # -> informe/media/demo_ares_u.mp4
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.highlights_video import CLIPS, T3  # noqa: E402
from scripts.pixel_t3 import STATES, CheckpointEnv  # noqa: E402
from scripts.pixel_t3_video import replay  # noqa: E402

W, H, FPS = 1280, 720, 30
RED, CREAM, DARK, YELLOW, BLUE, GREEN = (227, 53, 13), (248, 244, 230), (43, 45, 53), (255, 203, 5), (42, 117, 187), (63, 163, 77)


def main() -> int:
    from PIL import Image, ImageDraw, ImageFont

    f_big = ImageFont.truetype("arialbd.ttf", 40)
    f_mid = ImageFont.truetype("arialbd.ttf", 26)
    f_small = ImageFont.truetype("arial.ttf", 21)
    out = ROOT / "informe" / "media" / "demo_ares_u.mp4"
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)],
                            stdin=subprocess.PIPE)
    pipe = proc.stdin
    assert pipe is not None

    def write(img: Any, seconds: float = 1 / FPS) -> None:
        b = img.tobytes()
        for _ in range(max(1, int(seconds * FPS))):
            pipe.write(b)

    def card(lines: list[tuple[str, Any, tuple[int, int, int]]], seconds: float, bg: tuple[int, int, int] = RED) -> None:
        img = Image.new("RGB", (W, H), bg)
        d = ImageDraw.Draw(img)
        y = H // 2 - 35 * len(lines)
        for text, font, color in lines:
            d.text(((W - d.textlength(text, font=font)) / 2, y), text, fill=color, font=font)
            y += 64
        write(img, seconds)

    def video_file(path: Path) -> None:
        dec = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-vf",
                              f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=0x101218",
                              "-r", str(FPS), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
        pipe.write(dec.stdout)

    def fit(fr: Any, w: int, h: int) -> Any:
        im = Image.fromarray(fr[:192] if fr.shape[0] > 300 else fr)
        sc = min(w / im.width, h / im.height)
        return im.resize((int(im.width * sc), int(im.height * sc)), Image.Resampling.NEAREST)

    card([("ARES-U", f_big, (255, 255, 255)),
          ("Un agente que solo ve la pantalla y aprieta botones", f_mid, (255, 255, 255)),
          ("Ejemplos seleccionados de cada resultado; cifras completas en las diapositivas", f_small, (255, 225, 200))], 4)

    # 1. transfer
    card([("1. Transfiere lo aprendido a juegos nuevos", f_big, (255, 255, 255)),
          ("Mismo agente, misma semilla. Izquierda: sin experiencia. Derecha: con lo aprendido en los juegos anteriores.", f_small, (255, 255, 255)),
          ("En 70 partidas: más rápido en 41, más lento en 20 (12% menos tiempo)", f_mid, YELLOW)], 4)
    for path, label in ((ROOT / "artifacts/pixel/demo_emerald_s3.mp4", "Pokémon Esmeralda: llega al mundo en un tercio del tiempo"),
                        (ROOT / "artifacts/pixel/demo_negro_s9.mp4", "Pokémon Negro (DS, nunca usado para diseñar): sin experiencia no llega")):
        card([(label, f_mid, (255, 255, 255))], 2.5, DARK)
        video_file(path)

    # 2. exploration: random vs network on the same Rojo savestate
    card([("2. Explora mejor que el azar", f_big, (255, 255, 255)),
          ("Misma partida guardada en Pokémon Rojo; contador de casillas distintas visitadas", f_small, (255, 255, 255))], 3.5)
    ex = ROOT / "artifacts" / "pixel" / "explore_demo"
    runs = [("Botones al azar", json.loads((ex / "rojo_random_s0.json").read_text(encoding="utf-8")), (120, 120, 120)),
            ("Red de ARES-U", json.loads((ex / "rojo_ppo_s1.json").read_text(encoding="utf-8")), BLUE)]
    every = 12
    lanes = []
    for _, res, _ in runs:
        env = CheckpointEnv("rojo", seed=int(res["seed"]))
        env.load_state((STATES / res["state"]).read_bytes())
        env.frame_count, env.log = 0, []
        frames, nxt = [env.observe()], every
        for e in res["log"]:
            env.apply(e)
            while env.frame_count >= nxt:
                frames.append(env.observe())
                nxt += every
        env.close()
        lanes.append(frames)
    pw = (W - 60) // 2
    for i in range(max(len(f) for f in lanes) + FPS * 2):
        img = Image.new("RGB", (W, H), CREAM)
        d = ImageDraw.Draw(img)
        for k, ((name, res, col), frames) in enumerate(zip(runs, lanes)):
            x0 = 20 + k * (pw + 20)
            d.rectangle((x0, 20, x0 + pw, 62), fill=col)
            d.text((x0 + 12, 28), name, fill=(255, 255, 255), font=f_mid)
            im = fit(frames[min(i, len(frames) - 1)], pw, H - 180)
            img.paste(im, (x0 + (pw - im.width) // 2, 72))
            now = min(i, len(frames) - 1) * every
            tiles = max([t[1] for t in res["timeline"] if t[0] <= now] or [0])
            d.text((x0 + 12, H - 90), f"casillas visitadas: {tiles}", fill=DARK, font=f_big)
        write(img)

    # 3. type knowledge (simulator)
    card([("3. Sabe qué no funciona contra qué", f_big, (255, 255, 255)),
          ("Combates con especies de Gen 3 que nunca vio (entrenado solo con Gen 1)", f_small, (255, 255, 255))], 3)
    s = json.loads((ROOT / "artifacts/ares_u/battle/final/summary.json").read_text(encoding="utf-8"))
    rnd = 100 * s["baselines"]["matrix"]["gen3"]["random"]["greedy"]["ineffective_rate"]
    dqn = 100 * s["table"]["dqn"]["gen3"]["greedy"]["ineffective_rate"]
    tr = 100 * s["table"]["ppo"]["gen3"]["greedy"]["ineffective_rate"]
    img = Image.new("RGB", (W, H), CREAM)
    d = ImageDraw.Draw(img)
    d.text((60, 40), "Ataques lanzados contra un Pokémon inmune (% de los ataques)", fill=DARK, font=f_mid)
    for k, (name, v, col) in enumerate((("Azar", rnd, (150, 150, 150)), ("DQN del curso", dqn, BLUE), ("Transformer ARES-U", tr, RED))):
        y = 150 + k * 150
        d.text((60, y + 20), name, fill=DARK, font=f_mid)
        d.rectangle((380, y, 380 + int(800 * v / rnd), y + 80), fill=col)
        d.text((390 + int(800 * v / rnd), y + 20), f"{v:.2f}%", fill=DARK, font=f_big)
    d.text((60, H - 80), f"{rnd / tr:.0f} veces menos errores de tipo que el azar", fill=RED, font=f_big)
    write(img, 6)

    # 4. battles
    card([("4. Gana combates", f_big, (255, 255, 255)),
          ("Red de ARES-U entrenada para combatir mirando solo la pantalla", f_small, (255, 255, 255)),
          ("Es la técnica con mayor Elo del benchmark; gana el rival de Rojo 6 de 10 veces", f_mid, YELLOW)], 4)
    for agent, cp, seed, title, sub, ev, mx in CLIPS:
        res = json.loads((T3 / agent / f"{cp}_s{seed}.json").read_text(encoding="utf-8"))
        card([(title, f_mid, (255, 255, 255)), (sub, f_small, (255, 255, 255))], 2, DARK)
        frames = replay(res, ev, mx)
        end = res["cp_end_at"]
        for i, fr in enumerate(frames + [frames[-1]] * FPS * 2):
            img = Image.new("RGB", (W, H), CREAM)
            d = ImageDraw.Draw(img)
            d.rectangle((0, 0, W, 56), fill=RED)
            d.text((20, 12), title, fill=(255, 255, 255), font=f_mid)
            im = fit(fr, W - 80, H - 150)
            img.paste(im, ((W - im.width) // 2, 66))
            now = min(i, len(frames) - 1) * ev
            tl = [t for t in res["timeline"] if t[0] <= now]
            last = tl[-1] if tl else [0, 0, 0, 0, 1.0]
            d.text((20, H - 70), f"combates {int(last[1])}   ·   PS del equipo {last[4]:.0%}", fill=DARK, font=f_small)
            if end is not None and now >= end and res["cp_outcome"] == "won":
                d.rounded_rectangle((W - 360, H - 82, W - 20, H - 26), 10, fill=YELLOW)
                d.text((W - 340, H - 74), "¡COMBATE GANADO!", fill=DARK, font=f_mid)
            write(img)
        print("clip", cp, flush=True)
    card([("ARES-U", f_big, (255, 255, 255)), ("Transfiere, explora y combate viendo solo la pantalla", f_mid, (255, 255, 255)),
          ("github.com/crismoraga/ARES-PKMN", f_small, (255, 225, 200))], 4)
    pipe.close()
    proc.wait()
    print("wrote", out, float(np.round(0, 1)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
