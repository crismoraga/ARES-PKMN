"""T2 (exploration) task: metric accounting with fake snapshots, prefix replay, and one slow rojo smoke run."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ares_u.pixel.referee import RefereeSnapshot, invalid_snapshot
from ares_u.pixel.task_t2 import T2Meter, manifest_sha256, replay_prefix, split_t1

ROOT = Path(__file__).resolve().parents[1]
T1_ROJO = ROOT / "artifacts" / "pixel" / "t1" / "rojo_s0_v3.json"


def snap(map_id: tuple[int, ...] = (0, 1), x: int = 0, y: int = 0, battle: bool = False,
         unverified: tuple[str, ...] = ()) -> RefereeSnapshot:
    return RefereeSnapshot(game="fake", map_id=map_id, x=x, y=y, in_battle=battle, badges=0, party_count=1,
                           party_hp_frac=1.0, party_levels=[5], unverified=unverified)


def test_tiles_and_maps_count_distinct_field_positions() -> None:
    m = T2Meter(start_frame=100)
    for frame, s in enumerate([snap(x=1), snap(x=1), snap(x=2), snap((0, 2), 2, 2)], start=100):
        m.update(frame, s)
    out = m.metrics()
    assert out["tiles"] == 3 and out["maps"] == 2 and out["map_changes"] == 1
    assert out["maps_visited"] == [[0, 1], [0, 2]]
    assert m.map_trace == [[3, [0, 2]]]


def test_battle_snapshots_do_not_count_as_tiles_and_battles_are_rising_edges() -> None:
    m = T2Meter()
    seq = [snap(x=1), snap(x=1, battle=True), snap(x=1, battle=True), snap(x=1), snap(x=2, battle=True), snap(x=2)]
    for i, s in enumerate(seq):
        m.update(i * 30, s)
    out = m.metrics()
    assert out["battles"] == 2
    assert out["tiles"] == 2  # x=1, and x=2 seen outside battle at the end (the in-battle x=2 poll adds nothing)
    assert out["battle_frames"] == 90  # intervals that start at polls 1, 2 and 4 (each 30 frames)
    assert out["map_changes"] == 0


def test_battle_does_not_break_map_chain_and_first_valid_in_battle_is_baseline() -> None:
    m = T2Meter()
    m.update(0, snap(battle=True))             # baseline: not an edge
    m.update(10, snap(battle=False))
    m.update(20, snap((0, 5), battle=True))    # a map read during a battle is not a field position
    m.update(30, snap((0, 1)))                 # same map as before the battle: no change
    m.update(40, snap((0, 3)))
    out = m.metrics()
    assert out["battles"] == 1 and out["map_changes"] == 1 and out["maps"] == 2
    assert out["tiles"] == 2


def test_invalid_and_unreadable_polls_are_not_scored_and_their_frames_reported() -> None:
    m = T2Meter(start_frame=50)
    m.update(50, snap())
    m.update(80, invalid_snapshot("fake", "bad"))   # interval 50->80 follows a valid poll
    m.update(110, None)                               # interval 80->110 follows an invalid poll
    m.update(140, snap(x=9))                          # interval 110->140 follows an unreadable poll
    m.update(170, snap(x=9))
    out = m.metrics()
    assert out["polls"] == 5 and out["valid_polls"] == 3 and out["read_errors"] == 1
    assert out["invalid_frames"] == 60 and out["battle_frames"] == 0
    assert out["tiles"] == 2


def test_unverified_fields_are_reported_with_scored_intersection() -> None:
    m = T2Meter()
    m.update(0, snap(unverified=("player_controllable",)))
    m.update(1, snap(unverified=("x", "y", "badges")))
    out = m.metrics()
    assert out["unverified_fields"] == ["badges", "player_controllable", "x", "y"]
    assert out["scored_fields_unverified"] == ["x", "y"]


def test_curve_samples_every_interval_since_start() -> None:
    m = T2Meter(start_frame=1000, curve_every=100)
    m.update(1000, snap(x=0))
    m.update(1150, snap(x=1))
    m.update(1420, snap(x=2))
    assert m.curve == [[100, 2, 1], [200, 3, 1], [300, 3, 1], [400, 3, 1]]


class FakeEnv:
    def __init__(self) -> None:
        self.frame_count = 0
        self.applied: list[Any] = []

    def apply(self, entry: Any) -> None:
        self.applied.append(entry)
        self.frame_count += entry[2] + entry[3] if entry[0] == "p" else entry[1]


def test_replay_prefix_stops_at_first_entry_boundary_at_or_after_the_cut() -> None:
    log = [["p", 1, 8, 8], ["w", 4], ["p", 2, 8, 12], ["w", 4]]   # frame counts after each entry: 16, 20, 40, 44
    env = FakeEnv()
    assert replay_prefix(env, log, 20) == 2 and env.frame_count == 20
    env = FakeEnv()
    assert replay_prefix(env, log, 21) == 3 and env.frame_count == 40 and env.applied == log[:3]
    assert replay_prefix(FakeEnv(), log, 0) == 0
    with pytest.raises(ValueError):
        replay_prefix(FakeEnv(), log, 10 ** 6)


def test_split_t1_accepts_results_and_bare_manifests_and_rejects_failures() -> None:
    manifest = {"version": 1, "game": "rojo", "start": "power_on", "log": [["w", 5]], "checkpoints": []}
    got, frames, info = split_t1({"manifest": manifest, "frames_to_success": 5, "success": True})
    assert frames == 5 and got["game"] == "rojo" and info["success"] is True
    assert split_t1(manifest, start_frames=3)[1] == 3
    with pytest.raises(ValueError):
        split_t1({"manifest": manifest, "frames_to_success": None})
    with pytest.raises(ValueError):
        split_t1(manifest)
    with pytest.raises(ValueError):
        split_t1({"manifest": {**manifest, "log": [["L", "abc"]]}, "frames_to_success": 5})


def test_manifest_sha_is_stable_under_json_round_trip() -> None:
    manifest = {"game": "rojo", "log": [("w", 5), ("p", 1, 8, 8)], "checkpoints": [{"frame": 1, "frame_hash": "x"}]}
    again = json.loads(json.dumps({**manifest, "log": [list(e) for e in manifest["log"]]}))
    assert manifest_sha256(manifest) == manifest_sha256(again)


@pytest.mark.skipif(not T1_ROJO.exists(), reason="needs artifacts/pixel/t1/rojo_s0_v3.json")
def test_rojo_smoke_run_is_deterministic_and_its_manifest_replays() -> None:
    """Slow (~30 s: two replays of the 7850-frame T1 prefix plus three 400-frame T2 segments)."""
    from ares_u.pixel import task_t2
    from ares_u.pixel.kb import KnowledgeBase
    from ares_u.pixel.record import verify

    t1 = json.loads(T1_ROJO.read_text(encoding="utf-8"))
    task_t2._STATE_CACHE.clear()
    cold = task_t2.run_t2("rojo", t1, KnowledgeBase.empty(), 0, budget=400, use_cache=True)
    assert not cold["start"]["from_cache"] and cold["start"]["frames"] == t1["frames_to_success"]
    assert cold["start"]["exact_cut"] and cold["start"]["source_checkpoint_matches"] is True
    assert cold["frames_used"] >= 400 and cold["steps"] > 5 and cold["metrics"]["tiles"] >= 1
    assert cold["metrics"]["valid_polls"] > 0 and len(task_t2._STATE_CACHE) == 1
    again = task_t2.run_t2("rojo", t1, KnowledgeBase.empty(), 0, budget=400)   # default: replay, no cache
    assert not again["start"]["from_cache"]
    assert again["t2_log"] == cold["t2_log"] and again["metrics"]["tiles"] == cold["metrics"]["tiles"]
    assert again["kb_out_sha"] == cold["kb_out_sha"]
    assert verify(json.loads(json.dumps(cold["manifest"])))
    hot = task_t2.run_t2("rojo", t1, KnowledgeBase.empty(), 0, budget=400, use_cache=True)
    assert hot["start"]["from_cache"] and hot["start"]["frames"] == cold["start"]["frames"]
    assert hot["metrics"]["valid_polls"] > 0
