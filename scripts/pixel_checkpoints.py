"""Inspect candidate checkpoints (savestates with the first Pokemon already in the party) in PixelEnv.

    .venv/Scripts/python.exe scripts/pixel_checkpoints.py --game rojo rojo_wild_battle_1badge.state ...

Prints the referee snapshot after loading (and after 60 idle frames) and writes a PNG per state next to the
artifacts, so a human can check what the agent will see first. States are never distributed (ROM-derived).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ares_u.pixel.env import PixelEnv, referee_handle  # noqa: E402
from ares_u.pixel.referee import referee_for  # noqa: E402

STATES = ROOT / "artifacts" / "pixel" / "referee_states"
SHOTS = ROOT / "artifacts" / "pixel" / "checkpoints"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("states", nargs="+")
    args = ap.parse_args(argv)
    from PIL import Image

    SHOTS.mkdir(parents=True, exist_ok=True)
    env = PixelEnv(args.game, seed=0)
    ref = referee_for(args.game)
    try:
        for name in args.states:
            env.load_state((STATES / name).read_bytes())
            env.wait(60)
            snap = ref.snapshot(referee_handle(env))
            Image.fromarray(env.observe()).save(SHOTS / f"{Path(name).stem}.png")
            print(json.dumps({"state": name, "map": snap.map_id, "xy": [snap.x, snap.y], "battle": snap.in_battle,
                              "badges": snap.badges, "party": snap.party_levels, "hp": round(snap.party_hp_frac, 2),
                              "valid": snap.valid, "unverified": snap.unverified}), flush=True)
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
