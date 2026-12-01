"""Live demo of the pixel-only agent: two copies of the same agent play the same game from power-on, side by side.

Left:  empty knowledge base (KB).  Right: the KB accumulated on the previous games of the curriculum (x2 chain).
The agent only receives the screen and only presses buttons; the referee panel (RAM) is drawn for the audience and
never reaches the agent. The race ends when the referee sees the first steps in the world (task T1).

    # live race (GB/GBA run both copies in one process; NDS runs them one after the other)
    .venv/Scripts/python.exe scripts/pixel_demo.py live --game cristal --seed 3
    # backup video, regenerated bit-exactly from the button logs of the x2 experiment (no agent involved)
    .venv/Scripts/python.exe scripts/pixel_demo.py video --game negro --seed 0 --out demo_negro.mp4

Keys in the live window: SPACE pause, +/- speed (agent steps per frame drawn), ESC quit.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ares_u.pixel.agent import PixelAgent  # noqa: E402
from ares_u.pixel.env import PixelEnv, referee_handle  # noqa: E402
from ares_u.pixel.kb import KnowledgeBase  # noqa: E402
from ares_u.pixel.referee import referee_for  # noqa: E402
from ares_u.pixel.tasks import AgentView  # noqa: E402

CURRICULUM = ("rojo", "cristal", "firered", "emerald", "platino", "heartgold", "negro", "negro2")
TITLE = {"rojo": "Rojo (GB)", "cristal": "Cristal (GBC)", "firered": "Rojo Fuego (GBA)", "emerald": "Esmeralda (GBA)",
         "platino": "Platino (DS)", "heartgold": "HeartGold (DS)", "negro": "Negro (DS)", "negro2": "Negro 2 (DS)"}
X2 = ROOT / "artifacts" / "pixel" / "transfer" / "x2"
BUDGET = {"gb": 60_000, "gbc": 60_000, "gba": 60_000, "nds": 40_000}
OUTCOME_ES = {"moved": "se movió", "blocked": "chocó", "text_advanced": "avanzó texto", "menu_opened": "abrió menú",
              "menu_closed": "cerró menú", "cursor_moved": "movió cursor", "screen_changed": "pantalla nueva",
              "minor_change": "cambio menor", "nothing": "nada"}
CONTEXT_ES = {"blank": "negro", "battle": "combate", "battle_menu": "menú combate", "menu": "menú", "text": "texto",
              "field": "mundo", "scene": "escena"}


def chain_kb(game: str, seed: int) -> Path | None:
    """The KB the x2 chain had accumulated when it reached ``game`` (output of the previous game)."""
    i = CURRICULUM.index(game)
    if i == 0:
        return None
    prev = CURRICULUM[i - 1]
    for cond in ("chain", "empty"):  # the first game of the chain is its empty run
        path = X2 / cond / f"{prev}_s{seed}_kb.json"
        if path.exists() and (cond == "chain" or i == 1):
            return path
    return None


# ----------------------------------------------------------------------------- referee (audience only)

@dataclass
class Race:
    """T1 success rule of :func:`ares_u.pixel.tasks.run_t1`: 2 referee-seen steps of 1-2 tiles on one map."""
    game: str
    prev: tuple[tuple[int, ...], int, int] | None = None
    steps_seen: int = 0
    success_at: int | None = None
    where: str = "--"
    referee: Any = field(default=None)

    def __post_init__(self) -> None:
        self.referee = referee_for(self.game)

    def poll(self, env: PixelEnv) -> None:
        try:
            snap = self.referee.snapshot(referee_handle(env))
        except Exception:
            self.prev = None
            return
        if not snap.valid or snap.in_battle:
            self.prev, self.where = None, "combate" if snap.valid else "--"
            return
        here = (tuple(snap.map_id), int(snap.x), int(snap.y))
        self.where = f"mapa {'.'.join(map(str, here[0]))}  x={here[1]} y={here[2]}"
        if self.prev is not None and self.prev[0] == here[0] and 1 <= abs(here[1] - self.prev[1]) + abs(here[2] - self.prev[2]) <= 2:
            self.steps_seen += 1
            if self.steps_seen >= 2 and self.success_at is None:
                self.success_at = env.frame_count
        self.prev = here


@dataclass
class Lane:
    label: str
    kb_name: str
    env: PixelEnv
    agent: PixelAgent
    view: AgentView
    race: Race
    log: list[str] = field(default_factory=list)
    done: bool = False

    def step(self) -> None:
        if self.done:
            return
        rec = self.agent.step(self.view)
        self.race.poll(self.env)
        btn = rec.button.replace("touch:", "toque ")
        self.log.append(f"{CONTEXT_ES.get(rec.context, rec.context):>12s}  {btn:<8s} -> {OUTCOME_ES.get(rec.outcome, rec.outcome)}")
        self.log = self.log[-9:]
        if self.race.success_at is not None or self.env.frame_count >= BUDGET[self.env.console]:
            self.done = True


def make_lane(label: str, game: str, seed: int, kb_path: Path | None) -> Lane:
    kb = KnowledgeBase.empty() if kb_path is None else KnowledgeBase.load(kb_path)
    env = PixelEnv(game, seed=seed)
    agent = PixelAgent(kb, env.console, seed, learn=True, transfer="bounded")
    view = AgentView(env)
    games = list(dict.fromkeys(str(p["game"]) for p in kb.provenance))
    name = "vacía" if kb_path is None else ("aprendida en " + (" > ".join(games) if games else kb_path.stem))
    return Lane(label, name, env, agent, view, Race(game))


# ----------------------------------------------------------------------------- live window

def to_surface(pg: Any, frame: NDArray[np.uint8], height: int) -> Any:
    h, w = frame.shape[:2]
    scale = max(1, height // h)
    surf = pg.surfarray.make_surface(np.ascontiguousarray(frame.transpose(1, 0, 2)))
    return pg.transform.scale(surf, (w * scale, h * scale))


def draw_lane(pg: Any, screen: Any, font: Any, small: Any, lane: Lane, x0: int, width: int, height: int) -> None:
    color = (40, 120, 200) if "vacía" in lane.kb_name else (200, 60, 40)
    pg.draw.rect(screen, color, (x0, 0, width, 54))
    screen.blit(font.render(lane.label, True, (255, 255, 255)), (x0 + 12, 6))
    screen.blit(small.render(f"KB: {lane.kb_name}"[:70], True, (255, 255, 255)), (x0 + 12, 32))
    frame = lane.env.observe()
    surf = to_surface(pg, frame, height - 330)
    screen.blit(surf, (x0 + (width - surf.get_width()) // 2, 62))
    y = 62 + surf.get_height() + 8
    stats = [f"fotogramas: {lane.env.frame_count:,}   pasos del agente: {lane.agent.n_steps}",
             f"árbitro (RAM, el agente no lo ve): {lane.race.where}"]
    for line in stats:
        screen.blit(small.render(line, True, (230, 230, 230)), (x0 + 12, y))
        y += 22
    for line in lane.log:
        screen.blit(small.render(line, True, (180, 220, 180)), (x0 + 12, y))
        y += 19
    if lane.race.success_at is not None:
        msg = f"¡PRIMEROS PASOS EN EL MUNDO! fotograma {lane.race.success_at:,}"
        box = font.render(msg, True, (20, 20, 20))
        pg.draw.rect(screen, (250, 210, 60), (x0 + 8, height - 52, width - 16, 44))
        screen.blit(box, (x0 + 16, height - 46))
    elif lane.done:
        box = font.render("sin éxito en el presupuesto", True, (255, 255, 255))
        screen.blit(box, (x0 + 16, height - 46))


def cmd_live(args: argparse.Namespace) -> int:
    import pygame as pg

    kb_right = Path(args.kb) if args.kb else chain_kb(args.game, args.seed)
    pg.init()
    width, height = 1400, 860
    screen = pg.display.set_mode((width, height))
    pg.display.set_caption(f"ARES-U pixel-only: {TITLE[args.game]}  semilla {args.seed}")
    font, small = pg.font.SysFont("consolas", 22, bold=True), pg.font.SysFont("consolas", 16)
    nds = args.game in ("platino", "heartgold", "negro", "negro2")
    specs = [("SIN conocimiento previo", None), ("CON conocimiento de juegos anteriores", kb_right)]
    lanes: list[Lane | None] = [None, None]
    lanes[0] = make_lane(specs[0][0], args.game, args.seed, specs[0][1])
    if not nds:  # DeSmuME is one instance per process: the DS lanes run one after the other
        lanes[1] = make_lane(specs[1][0], args.game, args.seed, specs[1][1])
    speed, paused, clock, reported = args.speed, False, pg.time.Clock(), False
    t0 = time.time()
    while True:
        for ev in pg.event.get():
            if ev.type == pg.QUIT or (ev.type == pg.KEYDOWN and ev.key == pg.K_ESCAPE):
                pg.quit()
                return 0
            if ev.type == pg.KEYDOWN and ev.key == pg.K_SPACE:
                paused = not paused
            if ev.type == pg.KEYDOWN and ev.key in (pg.K_PLUS, pg.K_KP_PLUS, pg.K_EQUALS):
                speed = min(64, speed * 2)
            if ev.type == pg.KEYDOWN and ev.key in (pg.K_MINUS, pg.K_KP_MINUS):
                speed = max(1, speed // 2)
        if not paused:
            for _ in range(speed):
                for lane in lanes:
                    if lane is not None:
                        lane.step()
            if nds and lanes[0] is not None and lanes[0].done and lanes[1] is None:
                lanes[0].env.close()
                lanes[1] = make_lane(specs[1][0], args.game, args.seed, specs[1][1])
        screen.fill((18, 18, 24))
        half = width // 2
        for i, lane in enumerate(lanes):
            if lane is not None:
                draw_lane(pg, screen, font, small, lane, i * half, half, height)
            else:
                screen.blit(font.render("(espera: DS corre una copia a la vez)", True, (200, 200, 200)),
                            (i * half + 20, height // 2))
        pg.draw.line(screen, (90, 90, 90), (half, 0), (half, height), 2)
        foot = f"{TITLE[args.game]}  semilla {args.seed}  velocidad x{speed}  {time.time() - t0:5.0f} s   [ESPACIO pausa, +/- velocidad, ESC salir]"
        screen.blit(small.render(foot, True, (150, 150, 150)), (12, height - 18))
        pg.display.flip()
        clock.tick(60)
        if all(lane is not None and lane.done for lane in lanes) and not reported:
            reported = True
            print({ln.label: ln.race.success_at for ln in lanes if ln is not None}, flush=True)
        if args.exit_when_done and all(lane is not None and lane.done for lane in lanes):
            pg.quit()
            return 0


# ----------------------------------------------------------------------------- backup video from the button logs

def replay_frames(result: dict[str, Any], every: int) -> tuple[list[NDArray[np.uint8]], list[int]]:
    """Re-execute a result's button log (bit-exact), keeping one frame every ``every`` emulated frames."""
    m = result["manifest"]
    env = PixelEnv(result["game"], seed=int(m.get("seed", result["seed"])))
    frames, stamps, next_at = [env.observe()], [0], every
    try:
        for entry in m["log"]:
            env.apply(entry)
            if env.frame_count >= next_at:
                frames.append(env.observe())
                stamps.append(env.frame_count)
                next_at = env.frame_count + every
    finally:
        env.close()
    return frames, stamps


def cmd_video(args: argparse.Namespace) -> int:
    from PIL import Image, ImageDraw, ImageFont

    left = json.loads((X2 / "empty" / f"{args.game}_s{args.seed}.json").read_text(encoding="utf-8"))
    right = json.loads((X2 / "chain" / f"{args.game}_s{args.seed}.json").read_text(encoding="utf-8"))
    lanes = []
    for name, res in (("SIN conocimiento previo", left), ("CON conocimiento de juegos anteriores", right)):
        print(f"replaying {name} ({len(res['manifest']['log'])} log entries)...", flush=True)
        frames, stamps = replay_frames(res, args.every)
        lanes.append((name, res, frames, stamps))
    h0, w0 = lanes[0][2][0].shape[:2]
    scale = 3 if h0 <= 200 else 2
    pw, ph = w0 * scale, h0 * scale
    W, H = 2 * pw + 30, ph + 130
    W, H = W + W % 2, H + H % 2
    try:
        font = ImageFont.truetype("consola.ttf", 20)
        big = ImageFont.truetype("consolab.ttf", 22)
    except OSError:
        font = big = ImageFont.load_default()  # type: ignore[assignment]
    n = max(len(lane[2]) for lane in lanes) + args.fps * 3  # hold the final frame 3 s
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", args.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for i in range(n):
        canvas = Image.new("RGB", (W, H), (18, 18, 24))
        draw = ImageDraw.Draw(canvas)
        for k, (name, res, frames, stamps) in enumerate(lanes):
            j = min(i, len(frames) - 1)
            x0 = k * (pw + 30)
            canvas.paste(Image.fromarray(frames[j]).resize((pw, ph), Image.Resampling.NEAREST), (x0, 50))
            color = (40, 120, 200) if k == 0 else (200, 60, 40)
            draw.rectangle((x0, 0, x0 + pw, 44), fill=color)
            draw.text((x0 + 8, 10), name, fill=(255, 255, 255), font=big)
            draw.text((x0 + 8, ph + 58), f"fotograma {stamps[j]:,}", fill=(230, 230, 230), font=font)
            ok = res["success"] and stamps[j] >= int(res["frames_to_success"])
            if ok:
                draw.rectangle((x0, ph + 86, x0 + pw, H - 4), fill=(250, 210, 60))
                draw.text((x0 + 8, ph + 92), f"primeros pasos: fotograma {int(res['frames_to_success']):,}",
                          fill=(20, 20, 20), font=big)
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"wrote {args.out}  ({TITLE[args.game]}, semilla {args.seed}: vacía {left['frames_to_success']} vs "
          f"cadena {right['frames_to_success']} fotogramas)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    lv = sub.add_parser("live")
    lv.add_argument("--game", default="cristal", choices=CURRICULUM)
    lv.add_argument("--seed", type=int, default=0)
    lv.add_argument("--kb", default="", help="KB for the right lane (default: the x2 chain KB for this game/seed)")
    lv.add_argument("--speed", type=int, default=2, help="agent steps per drawn frame")
    lv.add_argument("--exit-when-done", action="store_true", help="close the window when both lanes finished")
    vd = sub.add_parser("video")
    vd.add_argument("--game", default="negro", choices=CURRICULUM)
    vd.add_argument("--seed", type=int, default=0)
    vd.add_argument("--every", type=int, default=60, help="emulated frames between video frames")
    vd.add_argument("--fps", type=int, default=30)
    vd.add_argument("--out", default="demo.mp4")
    args = ap.parse_args(argv)
    return cmd_live(args) if args.cmd == "live" else cmd_video(args)


if __name__ == "__main__":
    raise SystemExit(main())
