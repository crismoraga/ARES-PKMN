"""Run task T2 (exploration from the T1 end state) with the pixel-only agent.

    .venv/Scripts/python.exe scripts/pixel_t2.py --game rojo --seed 0 --t1-json artifacts/pixel/t1/rojo_s0_v3.json \
        --kb-in none --kb-out kb.json --frames 30000 --json out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ares_u.pixel.kb import KnowledgeBase  # noqa: E402
from ares_u.pixel.task_t2 import run_t2  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--t1-json", required=True, help="T1 result json (or a bare manifest) that defines the start state")
    ap.add_argument("--start-frames", type=int, default=None, help="cut frame (needed only for a bare manifest)")
    ap.add_argument("--kb-in", default="none", help="KB json path or 'none' for an empty KB")
    ap.add_argument("--kb-out", default="", help="where to save the updated KB ('' = do not save)")
    ap.add_argument("--frames", type=int, default=None, help="budget in frames (default: GB/GBA 30000, NDS 15000)")
    ap.add_argument("--json", default="", help="result json path")
    ap.add_argument("--no-learn", action="store_true", help="freeze the input KB (a private clone adapts in-run)")
    ap.add_argument("--nds-backend", default=None)
    args = ap.parse_args(argv)
    t1 = json.loads(Path(args.t1_json).read_text(encoding="utf-8"))
    kb = KnowledgeBase.empty() if args.kb_in.lower() == "none" else KnowledgeBase.load(args.kb_in)
    res = run_t2(args.game, t1, kb, args.seed, args.frames, learn=not args.no_learn, nds_backend=args.nds_backend,
                 kb_out=args.kb_out or None, start_frames=args.start_frames)
    res.pop("kb")
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
    m = res["metrics"]
    summary = {k: m[k] for k in ("tiles", "maps", "map_changes", "battles", "battle_frames", "invalid_frames",
                                 "unverified_fields", "scored_fields_unverified")}
    summary.update({k: res[k] for k in ("game", "seed", "budget", "frames_used", "steps", "wall_seconds")})
    summary["start"] = {k: res["start"][k] for k in ("frames", "exact_cut", "source_checkpoint_matches", "from_cache")}
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
