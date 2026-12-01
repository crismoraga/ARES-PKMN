"""Universal player: Gen 2 (Cristal) adapter reads on the saved dev state, no agent."""
from __future__ import annotations

from pathlib import Path

import pytest

from ares_u.gal.backends import MULTI_DLL
from ares_u.gal.games import game

ROOT = Path(__file__).resolve().parents[1]
C1 = ROOT / "artifacts" / "universal" / "dev" / "c1.state"

pytestmark = pytest.mark.skipif(not MULTI_DLL.exists() or not game("cristal").rom.exists() or not C1.exists(),
                                reason="multi-core shim, Cristal ROM or dev state missing")


@pytest.fixture(scope="module")
def adapter():  # type: ignore[no-untyped-def]
    from ares_u.universal.gen2 import Gen2Adapter

    ad = Gen2Adapter(game("cristal"))
    ad.load_state(C1.read_bytes())
    ad.wait(2)
    yield ad
    ad.close()


def test_snapshot_in_players_room(adapter) -> None:  # type: ignore[no-untyped-def]
    snap = adapter.snapshot()
    assert snap.mode == "overworld" and snap.battle is None
    assert snap.party == () and snap.badges == 0
    assert adapter.map_name(snap.map) == "Casa (2F)"
    info = adapter.map_info()
    assert info.key == snap.map and info.width > 0 and info.height > 0
    assert info.inside(snap.x, snap.y)
    assert any(w.dest_map is not None for w in info.warps)  # the stairs down


def test_gym_labels_and_rival_milestone(adapter) -> None:  # type: ignore[no-untyped-def]
    from ares_u.universal.gen2 import RIVAL_FLAGS, STORY_MAPS

    assert adapter.is_gym((10, 7))                          # Gimnasio Malva (Falkner)
    assert not adapter.is_gym(STORY_MAPS["violet"])
    snap = adapter.snapshot()
    reached = adapter.milestones(snap, {STORY_MAPS["cherrygrove"]}, set(RIVAL_FLAGS) | {"first_battle_won"})
    assert "rival_beaten" in reached and "cherrygrove" in reached and "starter" not in reached


LAB = ROOT / "artifacts" / "universal" / "runs" / "diag-c2" / "latest.state"  # in Elm's lab, balls on the table


@pytest.mark.skipif(not LAB.exists(), reason="Elm's lab diagnostic state missing")
def test_starter_balls_are_items(adapter) -> None:  # type: ignore[no-untyped-def]
    adapter.load_state(LAB.read_bytes())
    adapter.wait(2)
    balls = [n for n in adapter.npcs() if n.is_item]
    assert sorted((n.x, n.y) for n in balls) == [(6, 3), (7, 3), (8, 3)]
    assert all(not n.is_item for n in adapter.npcs() if n not in balls)  # Elm himself
    adapter.load_state(C1.read_bytes())
    adapter.wait(2)
