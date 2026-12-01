"""Live view of the battle PPO fine-tuning (scripts/pixel_battle_ppo.py): what worker 0 sees right now, and the
learning curves (damage dealt, opponents fainted and return per episode, share of A presses) as they are written.

    .venv/Scripts/python.exe scripts/pixel_battle_dashboard.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "pixel" / "battle_ppo"


def main() -> int:
    import pygame as pg

    pg.init()
    W, H = 1400, 820
    screen = pg.display.set_mode((W, H))
    pg.display.set_caption("ARES-U: entrenamiento PPO de combate desde píxeles (en vivo)")
    font, small = pg.font.SysFont("arial", 24, bold=True), pg.font.SysFont("arial", 17)
    clock = pg.time.Clock()
    live = None
    last_png = 0.0
    while True:
        for ev in pg.event.get():
            if ev.type == pg.QUIT or (ev.type == pg.KEYDOWN and ev.key == pg.K_ESCAPE):
                pg.quit()
                return 0
        rows = []
        path = OUT / "metrics.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        png = OUT / "live.png"
        if png.exists() and png.stat().st_mtime != last_png:
            try:
                img = pg.image.load(str(png))
                live = img
                last_png = png.stat().st_mtime
            except pg.error:
                pass
        screen.fill((16, 18, 26))
        screen.blit(font.render("Entrenamiento en vivo: CNN (E4) + PPO, recompensa = barras de PS vistas en píxeles",
                                True, (255, 255, 255)), (16, 10))
        if live is not None:
            iw, ih = live.get_size()
            sc = min(520 / iw, 560 / ih)
            screen.blit(pg.transform.scale(live, (int(iw * sc), int(ih * sc))), (16, 56))
            screen.blit(small.render("lo que ve el agente 0 ahora", True, (200, 200, 200)), (16, 56 + int(ih * sc) + 6))
        series = [("ep_damage", "daño infligido por episodio (barras rivales)", (231, 76, 60)),
                  ("ep_wins", "rivales debilitados por episodio", (241, 196, 15)),
                  ("ep_return", "retorno por episodio", (46, 204, 113)),
                  ("a_share", "fracción de pulsaciones A", (52, 152, 219))]
        x0, y0, pw, ph = 580, 56, 800, 170
        for k, (key, label, color) in enumerate(series):
            top = y0 + k * (ph + 12)
            pg.draw.rect(screen, (30, 33, 45), (x0, top, pw, ph))
            pts = [(r["steps"], r[key]) for r in rows if r.get(key) is not None]
            screen.blit(small.render(label, True, color), (x0 + 8, top + 4))
            if len(pts) >= 2:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                lo, hi = min(ys), max(ys)
                hi = hi if hi > lo else lo + 1e-6
                coords = [(x0 + 10 + (pw - 20) * (x - xs[0]) / max(1, xs[-1] - xs[0]),
                           top + ph - 10 - (ph - 40) * (y - lo) / (hi - lo)) for x, y in pts]
                pg.draw.lines(screen, color, False, coords, 2)
                screen.blit(small.render(f"{ys[-1]:.3f}  (min {lo:.3f}, max {hi:.3f})", True, (230, 230, 230)),
                            (x0 + pw - 300, top + 4))
        if rows:
            r = rows[-1]
            info = (f"actualización {r['update']}   pasos {r['steps']:,}   {r['minutes']:.1f} min   "
                    f"episodios {r['episodes']}")
            screen.blit(small.render(info, True, (250, 210, 60)), (16, H - 30))
        pg.display.flip()
        clock.tick(4)
        time.sleep(0.05)


if __name__ == "__main__":
    sys.exit(main())
