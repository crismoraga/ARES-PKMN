"""ARES-U universal player: run the game-agnostic agent on a Game Boy Pokemon game.

Examples::

    python -m scripts.ares_u_universal run --game rojo --frames 2000000
    python -m scripts.ares_u_universal run --game cristal --kb artifacts/universal/knowledge.json --sequence 2
    python -m scripts.ares_u_universal run --game cristal --kb-empty --run-id universal-cristal-nokb --no-publish
    python -m scripts.ares_u_universal run --game rojo --resume        # continue from runs/<run-id>/latest.state

Runs write ``artifacts/universal/runs/<run-id>/`` (log.txt, report.json, latest.state, m_<milestone>.state)
and publish live status as ``artifacts/live/<run-id>/``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ares_u.gal.games import game  # noqa: E402
from ares_u.universal.adapter import GameAdapter  # noqa: E402
from ares_u.universal.agent import UniversalAgent  # noqa: E402
from ares_u.universal.knowledge import DEFAULT_PATH, KnowledgeBase  # noqa: E402

UNIVERSAL = ROOT / "artifacts" / "universal"
DEFAULT_STARTS = {"rojo": UNIVERSAL / "dev" / "r1.state", "cristal": UNIVERSAL / "dev" / "c1.state"}


def make_adapter(key: str) -> GameAdapter:
    spec = game(key)
    if spec.generation == 1:
        from ares_u.universal.gen1 import Gen1Adapter

        return Gen1Adapter(spec)
    if spec.generation == 2:
        from ares_u.universal.gen2 import Gen2Adapter

        return Gen2Adapter(spec)
    raise SystemExit(f"no universal adapter for generation {spec.generation} ({key})")


SNAPSHOT_PATH = UNIVERSAL / "kb_rojo_snapshot.json"


def resolve_kb_path(args: argparse.Namespace) -> Path:
    """``--kb live`` = the shared knowledge.json; ``--kb PATH`` = that file; otherwise transfer runs (any game but
    Rojo, or --sequence > 1) load the frozen Rojo snapshot and the first game keeps using the live KB."""
    if args.kb == "live":
        return Path(DEFAULT_PATH)
    if args.kb:
        return Path(args.kb)
    transfer = args.game != "rojo" or args.sequence > 1
    return SNAPSHOT_PATH if transfer and SNAPSHOT_PATH.exists() else Path(DEFAULT_PATH)


def cmd_run(args: argparse.Namespace) -> int:
    run_id = args.run_id or f"universal-{args.game}"
    run_dir = UNIVERSAL / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    kb_path = resolve_kb_path(args)
    kb = KnowledgeBase.empty(kb_path) if args.kb_empty else KnowledgeBase.load(kb_path)
    if kb_path == SNAPSHOT_PATH:
        kb.path = run_dir / "kb.json"  # the frozen snapshot is read-only: this run keeps its own copy
    use_textbook = not getattr(args, "no_textbook", False)
    use_brain = not args.no_brain and use_textbook  # the brain carries its own textbook chart
    adapter = make_adapter(args.game)
    start = Path(args.start) if args.start else DEFAULT_STARTS.get(args.game)
    if args.resume and (run_dir / "latest.state").exists():
        start = run_dir / "latest.state"
    if start is None or not start.exists():
        raise SystemExit(f"start state not found: {start}")
    adapter.load_state(start.read_bytes())
    adapter.wait(2)
    log_handle = (run_dir / "log.txt").open("a", encoding="utf-8")

    def log(line: str) -> None:
        log_handle.write(line + "\n")
        log_handle.flush()
        if args.verbose:
            print(line, flush=True)

    log(f"=== run {run_id} game={args.game} start={start} kb={kb_path} empty={args.kb_empty} "
        f"sequence={args.sequence} textbook={use_textbook} brain={use_brain} t={time.strftime('%Y-%m-%d %H:%M:%S')}")
    agent = UniversalAgent(adapter, kb, run_id=run_id, run_dir=run_dir, sequence=args.sequence,
                           publish=not args.no_publish, seed=args.seed, use_brain=use_brain, log=log, kb_save=args.kb_save,
                           use_textbook=use_textbook)
    memory = start.with_suffix(".mem")
    if memory.exists() and not args.fresh_memory:
        agent.load_memory(memory)  # resume as the same agent: map graph, heal spots, pending quests
    report = agent.run(max_frames=args.frames, max_seconds=args.seconds)
    log(f"=== end frames={report['frames']} milestones={list(report['milestones'])}")
    print(json.dumps({"milestones": {k: v["frame"] for k, v in report["milestones"].items()},
                      "stats": report["stats"], "maps_visited": report["maps_visited"]}, ensure_ascii=False))
    adapter.close()
    return 0


TRANSFER_MILESTONES = ("starter", "left_new_bark", "first_battle_won", "cherrygrove", "mr_pokemon_house",
                       "rival_beaten", "violet", "zephyr_badge")


def transfer_table(with_kb: dict[str, Any], without: dict[str, Any],
                   milestones: tuple[str, ...] = TRANSFER_MILESTONES) -> list[str]:
    """Markdown rows: frames / actions / wasted actions to each milestone, with vs without the KB."""
    rows = ["| hito | frames con KB | frames sin KB | ratio sin/con | acciones con/sin | desperdiciadas con/sin |",
            "|---|---:|---:|---:|---:|---:|"]
    for name in milestones:
        a, b = with_kb["milestones"].get(name), without["milestones"].get(name)

        def cell(m: dict[str, Any] | None, field: str) -> str:
            return "-" if m is None or m.get(field) is None else f"{m[field]:,}"
        ratio = f"{b['frame'] / a['frame']:.2f}" if a and b and a["frame"] else "-"
        rows.append(f"| {name} | {cell(a, 'frame')} | {cell(b, 'frame')} | {ratio} | "
                    f"{cell(a, 'actions')} / {cell(b, 'actions')} | {cell(a, 'wasted')} / {cell(b, 'wasted')} |")
    return rows


def cmd_transfer(args: argparse.Namespace) -> int:
    runs = UNIVERSAL / "runs"
    with_kb = json.loads((runs / args.with_kb / "report.json").read_text(encoding="utf-8"))
    without = json.loads((runs / args.without / "report.json").read_text(encoding="utf-8"))
    lines = [f"# Transferencia Rojo -> Cristal (generado {time.strftime('%Y-%m-%d %H:%M')})", "",
             f"Con KB: `{args.with_kb}` ({with_kb['frames']:,} frames, {with_kb['maps_visited']} mapas). "
             f"Sin KB (control): `{args.without}` ({without['frames']:,} frames, {without['maps_visited']} mapas).",
             "", *transfer_table(with_kb, without), ""]
    for label, report in (("con KB", with_kb), ("sin KB", without)):
        st = report["stats"]
        lines.append(f"- {label}: combates {st.get('battles', 0)} (ganados {st.get('wins', 0)}, derrotas "
                     f"{st.get('losses', 0)}), atascos {st.get('stalls', 0)}, recargas {st.get('reloads', 0)}, "
                     f"pasos bloqueados {st.get('walk_blocked', 0)}, pasos aleatorios {st.get('random_steps', 0)}, "
                     f"heredado {report.get('inherited', {})}")
    out = Path(args.out)
    if args.append_notes and out.exists():
        lines += ["", out.read_text(encoding="utf-8").split("<!-- notes -->", 1)[-1].strip()]
    out.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
    print(out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="play a game with the universal agent")
    run.add_argument("--game", required=True, choices=("rojo", "cristal"))
    run.add_argument("--start", help="savestate to start from (default: artifacts/universal/dev/<game>)")
    run.add_argument("--resume", action="store_true", help="continue from runs/<run-id>/latest.state")
    run.add_argument("--frames", type=int, default=1_000_000)
    run.add_argument("--seconds", type=float, default=1e12)
    run.add_argument("--kb", help=f"knowledge base path, or 'live' for {DEFAULT_PATH}; default: the live KB for Rojo, "
                                  f"the frozen {SNAPSHOT_PATH.name} for transfer runs (other games / --sequence > 1)")
    run.add_argument("--kb-save", choices=("milestone", "always", "never"), default="milestone",
                     help="when this run merges its knowledge into its KB file (default: only at milestones)")
    run.add_argument("--kb-empty", action="store_true", help="start from an empty knowledge base")
    run.add_argument("--run-id")
    run.add_argument("--sequence", type=int, default=1, help="position of this game in the curriculum")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--no-publish", action="store_true")
    run.add_argument("--no-brain", action="store_true", help="use the built-in type-chart policy only")
    run.add_argument("--no-textbook", action="store_true",
                     help="ablation: type effectiveness only from what was measured in play (KB.effectiveness("
                          "use_textbook=False) in the agent policy); implies --no-brain, whose chart is built in")
    run.add_argument("--verbose", action="store_true")
    run.add_argument("--fresh-memory", action="store_true", help="ignore <start>.mem (agent memory) next to the state")
    run.set_defaults(func=cmd_run)
    tr = sub.add_parser("transfer", help="write the with/without knowledge-base comparison")
    tr.add_argument("--with-kb", default="universal-cristal")
    tr.add_argument("--without", default="universal-cristal-nokb")
    tr.add_argument("--out", default=str(UNIVERSAL / "transfer.md"))
    tr.add_argument("--append-notes", action="store_true", help="keep the text after <!-- notes --> in --out")
    tr.set_defaults(func=cmd_transfer)
    args = parser.parse_args(argv)
    result: Any = args.func(args)
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
