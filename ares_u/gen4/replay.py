"""Replay the recorded Platino story log (``artifacts/gen4/story/platino/story_log.json``) on another backend.

The commands are position-driven (walk/goto read the RAM Location), so the same log reproduces the story on
melonDS from its own post-intro bedroom state even though frame timings differ. Each step's final Location
is compared with the logged one; states go to ``artifacts/gen4/story/platino_<backend>/``.

    python -m ares_u.gen4.replay --backend melonds --start artifacts/ares_u/gal/intro/platino_melonds_assisted/a060000.state
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ares_u.gen4.driver import ROOT, Driver, make_nds_bridge


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backend", default="melonds")
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--until", default="p42_route")
    args = parser.parse_args()
    log = json.loads((ROOT / "artifacts/gen4/story/platino/story_log.json").read_text(encoding="utf-8"))
    out = ROOT / "artifacts" / "gen4" / "story" / f"platino_{args.backend}"
    out.mkdir(parents=True, exist_ok=True)
    bridge = make_nds_bridge("platino", args.backend)
    bridge.load_state(args.start.read_bytes())
    driver = Driver(bridge, "platino")
    report = []
    for entry in log:
        for command in entry["cmds"].split():
            driver.execute(command)
        loc = driver.location()
        ok = entry["loc"][0] is None or loc[:4] == entry["loc"][:4]
        report.append({"to": entry["to"], "loc": loc, "logged": entry["loc"], "match": ok,
                       "party": driver.party_summary()})
        (out / f"{entry['to']}.state").write_bytes(bridge.save_state())
        print("@@STEP", entry["to"], loc[:4], entry["loc"][:4], "OK" if ok else "DIFF", flush=True)
        if entry["to"] == args.until:
            break
    (out / "replay_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
