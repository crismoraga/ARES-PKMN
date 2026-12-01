"""Demo highlights (selected episodes, labelled as such): the pixel battle network winning from checkpoints, and the
knowledge-transfer race. Every clip is replayed exactly from its recorded button log.

    .venv/Scripts/python.exe scripts/highlights_video.py   # -> informe/media/destacados.mp4
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.pixel_t3_video import replay  # noqa: E402

T3 = ROOT / "artifacts" / "pixel" / "t3"
# (agent dir, checkpoint, seed, title, subtitle, emulated frames per video frame, max frames)
CLIPS = [
    ("ppo_ft", "firered_B", 8, "Pokémon Rojo Fuego (GBA): combate contra entrenador",
     "Red de combate ARES-U (solo píxeles)", 4, 3200),
    ("ppo_ft", "rojo_B", 2, "Pokémon Rojo (GB): combate contra el rival",
     "Red de combate ARES-U: gana donde ninguna otra técnica ganó", 16, 14600),
    ("ppo_ft2", "negro_B", 3, "Pokémon Negro (Nintendo DS): combate contra el rival",
     "Red de combate ARES-U", 8, 7400),
    ("ppo_ft2", "rojo_A", 1, "Pokémon Rojo (GB): combates salvajes en la hierba",
     "Red de combate ARES-U: encadena combates y los gana", 12, 7200),
]
W, H, FPS = 1280, 720, 30


def main() -> int:
    from PIL import Image, ImageDraw, ImageFont

    f_big = ImageFont.truetype("arialbd.ttf", 38)
    f_mid = ImageFont.truetype("arialbd.ttf", 26)
    f_small = ImageFont.truetype("arial.ttf", 20)
    out = ROOT / "informe" / "media" / "destacados.mp4"
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)],
                            stdin=subprocess.PIPE)
    assert proc.stdin is not None

    def card(lines: list[tuple[str, Any, tuple[int, int, int]]], seconds: float) -> None:
        img = Image.new("RGB", (W, H), (227, 53, 13))
        d = ImageDraw.Draw(img)
        d.rectangle((0, H // 2 + 120, W, H), fill=(255, 255, 255))
        y = H // 2 - 50 * len(lines) // 2 - 40
        for text, font, color in lines:
            d.text(((W - d.textlength(text, font=font)) / 2, y), text, fill=color, font=font)
            y += 60
        for _ in range(int(seconds * FPS)):
            proc.stdin.write(img.tobytes())  # type: ignore[union-attr]

    card([("ARES-U en acción", f_big, (255, 255, 255)),
          ("Un agente que solo ve la pantalla y aprieta botones", f_mid, (255, 255, 255)),
          ("Ejemplos seleccionados; los resultados completos están en las diapositivas", f_small, (255, 230, 200))], 4)
    race = ROOT / "artifacts" / "pixel" / "demo_emerald_s3.mp4"
    if race.exists():
        card([("Transferencia: mismo agente, Pokémon Esmeralda", f_big, (255, 255, 255)),
              ("Derecha: con lo aprendido en Rojo, Cristal y Rojo Fuego (nunca jugó Esmeralda)", f_small, (255, 255, 255))], 3)
        dec = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(race), "-vf",
                              f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2",
                              "-r", str(FPS), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
        proc.stdin.write(dec.stdout)
    for agent, cp, seed, title, sub, every, max_frames in CLIPS:
        res = json.loads((T3 / agent / f"{cp}_s{seed}.json").read_text(encoding="utf-8"))
        card([(title, f_big, (255, 255, 255)), (sub, f_mid, (255, 255, 255))], 2.5)
        frames = replay(res, every, max_frames)
        end = res["cp_end_at"]
        for i, fr in enumerate(frames + [frames[-1]] * FPS * 2):
            if fr.shape[0] > 300:
                fr = fr[:192]
            img = Image.new("RGB", (W, H), (248, 244, 230))
            d = ImageDraw.Draw(img)
            d.rectangle((0, 0, W, 56), fill=(227, 53, 13))
            d.text((20, 12), title, fill=(255, 255, 255), font=f_mid)
            im = Image.fromarray(fr)
            sc = min((W - 80) / im.width, (H - 150) / im.height)
            im = im.resize((int(im.width * sc), int(im.height * sc)), Image.Resampling.NEAREST)
            img.paste(im, ((W - im.width) // 2, 66))
            now = min(i, len(frames) - 1) * every
            tl = [t for t in res["timeline"] if t[0] <= now]
            last = tl[-1] if tl else [0, 0, 0, 0, 1.0]
            d.text((20, H - 70), f"combates {int(last[1])}   ·   PS del equipo {last[4]:.0%}   ·   velocidad x{every * FPS // 60}",
                   fill=(43, 45, 53), font=f_small)
            if end is not None and now >= end and res["cp_outcome"] == "won":
                d.rounded_rectangle((W - 360, H - 82, W - 20, H - 26), 10, fill=(255, 203, 5))
                d.text((W - 340, H - 74), "¡COMBATE GANADO!", fill=(43, 45, 53), font=f_mid)
            proc.stdin.write(img.tobytes())
        print("clip", cp, flush=True)
    card([("ARES-U", f_big, (255, 255, 255)), ("github.com/crismoraga/ARES-PKMN", f_mid, (255, 255, 255))], 3)
    proc.stdin.close()
    proc.wait()
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
