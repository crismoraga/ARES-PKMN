"""Exploration demo episodes: the E4 pixel PPO network vs random buttons from an overworld savestate, counting distinct
tiles visited (scorer). Produces episodes to pick demo clips from.

    .venv/Scripts/python.exe scripts/explore_demo.py --state cristal_starter.state --game cristal --seeds 0 1 2 3 4 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.pixel_t3 import STATES, CheckpointEnv, PPOAgent, RandomAgent  # noqa: E402

OUT = ROOT / "artifacts" / "pixel" / "explore_demo"


def main(argv: list[str] | None = None) -> int:
    from ares_u.pixel.env import referee_handle
    from ares_u.pixel.referee import referee_for
    from ares_u.pixel.tasks import AgentView

    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--game", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--frames", type=int, default=7200)
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    ref = referee_for(args.game)
    for agent_name in ("ppo", "random"):
        for seed in args.seeds:
            env = CheckpointEnv(args.game, seed=seed)
            env.load_state((STATES / args.state).read_bytes())
            env.frame_count, env.log = 0, []
            agent = PPOAgent(seed) if agent_name == "ppo" else RandomAgent(seed)
            view = AgentView(env)
            tiles: set[tuple[tuple[int, ...], int, int]] = set()
            timeline = []
            while env.frame_count < args.frames:
                agent.step(view)
                try:
                    s = ref.snapshot(referee_handle(env))
                    if s.valid and not s.in_battle:
                        tiles.add((tuple(s.map_id), s.x, s.y))
                except Exception:
                    pass
                timeline.append([env.frame_count, len(tiles)])
            res = {"game": args.game, "state": args.state, "agent": agent_name, "seed": seed, "tiles": len(tiles),
                   "timeline": timeline, "log": [list(e) for e in env.log], "frames": env.frame_count}
            env.close()
            (OUT / f"{args.game}_{agent_name}_s{seed}.json").write_text(json.dumps(res), encoding="utf-8")
            print(agent_name, seed, len(tiles), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
