"""Run task T1 (leave the intro and move on the overworld) with the pixel-only agent.

    .venv/Scripts/python.exe scripts/pixel_t1.py --game rojo --seed 0 --kb-in none --kb-out kb.json \
        --max-frames 60000 --json out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ares_u.pixel.kb import KnowledgeBase  # noqa: E402
from ares_u.pixel.tasks import run_t1  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kb-in", default="none", help="KB json path or 'none' for an empty KB")
    ap.add_argument("--kb-out", default="", help="where to save the updated KB ('' = do not save)")
    ap.add_argument("--max-frames", type=int, default=60000)
    ap.add_argument("--json", default="", help="result json path")
    ap.add_argument("--no-learn", action="store_true", help="freeze the input KB (a private clone adapts in-run)")
    ap.add_argument("--nds-backend", default=None)
    ap.add_argument("--transfer", default="bounded", help="how the input KB is used: naive|family|bounded|family_bounded")
    args = ap.parse_args(argv)
    kb = KnowledgeBase.empty() if args.kb_in.lower() == "none" else KnowledgeBase.load(args.kb_in)
    res = run_t1(args.game, kb, args.seed, args.max_frames, learn=not args.no_learn, nds_backend=args.nds_backend,
                 kb_out=args.kb_out or None, transfer=args.transfer)
    res.pop("kb")
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
    keys = ("game", "seed", "success", "frames_to_success", "frames_used", "steps", "wall_seconds", "first_pos",
            "success_pos", "tile_px")
    print(json.dumps({k: res[k] for k in keys}))
    return 0 if res["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
