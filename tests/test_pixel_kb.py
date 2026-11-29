"""Tests for the game-agnostic pixel knowledge base (ares_u.pixel.kb)."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import pytest

from ares_u.pixel.kb import MERGE_DIST, SCHEMA_VERSION, Counts, KnowledgeBase, PrototypeSet, Stat


def _stat(xs: list[float]) -> Stat:
    s = Stat()
    for x in xs:
        s.add(x)
    return s


def test_stat_matches_direct_computation() -> None:
    xs = [1.0, 4.0, 2.5, 9.0, -3.0, 0.5]
    s = _stat(xs)
    assert s.n == len(xs)
    assert s.mean == pytest.approx(statistics.fmean(xs))
    assert s.var == pytest.approx(statistics.variance(xs))


def test_stat_var_small_n() -> None:
    assert Stat().var == 0.0
    assert _stat([3.0]).var == 0.0


def test_stat_merge_equals_concatenation() -> None:
    a, b = [1.0, 2.0, 7.0], [4.0, 4.5, -1.0, 8.0]
    m = _stat(a).merge(_stat(b))
    d = _stat(a + b)
    assert (m.n, m.mean, m.var) == (d.n, pytest.approx(d.mean), pytest.approx(d.var))
    assert Stat().merge(Stat()) == Stat()
    e = Stat().merge(_stat(a))
    assert e.mean == pytest.approx(statistics.fmean(a))


def test_stat_ucb() -> None:
    s = _stat([1.0, 0.0])
    assert s.ucb(0.0, 10) == pytest.approx(0.5)
    assert s.ucb(1.0, 10) == pytest.approx(0.5 + math.sqrt(math.log(10) / 2))
    assert Stat().ucb(1.0, 10) == math.inf


def test_counts_prob_and_top() -> None:
    c = Counts()
    assert c.top() is None
    c.add("moved", 3)
    c.add("blocked")
    assert c.total == 4
    assert c.prob("moved") == pytest.approx(3.5 / 5.0)
    assert c.prob("never", prior=0.5) == pytest.approx(0.5 / 5.0)
    assert c.top() == "moved"
    c.add("blocked", 2)  # 3 vs 3 -> tie by name
    assert c.top() == "blocked"


def test_prototype_create_and_match() -> None:
    ps = PrototypeSet()
    a = ps.observe([0.0, 0.0], 0.5)
    b = ps.observe([10.0, 10.0], 0.5)
    assert (a, b) == (0, 1)
    assert ps.observe([0.1, 0.0], 0.5) == a
    assert ps.get(a) is not None and ps.get(a).n == 2  # type: ignore[union-attr]
    assert ps.get(a).centroid == pytest.approx([0.05, 0.0])  # type: ignore[union-attr]
    assert ps.classify([9.9, 10.0], 0.5)[0] == b


def test_prototype_threshold_and_length() -> None:
    ps = PrototypeSet()
    assert ps.classify([1.0], 5.0) == (None, math.inf)
    ps.observe([0.0, 0.0], 1.0)
    pid, d = ps.classify([3.0, 4.0], 1.0)
    assert pid is None and d == pytest.approx(5.0)
    assert ps.classify([3.0, 4.0], 5.0)[0] == 0
    # different length never matches, even with a huge threshold
    assert ps.classify([0.0], 1e9) == (None, math.inf)
    assert ps.observe([0.0], 1e9) == 1
    assert len(ps.entries) == 2


def test_prototype_labels() -> None:
    ps = PrototypeSet()
    pid = ps.observe([1.0, 2.0], 0.1)
    assert ps.get(pid).label is None  # type: ignore[union-attr]
    ps.set_label(pid, "menu")
    assert ps.get(pid).label == "menu"  # type: ignore[union-attr]
    with pytest.raises(KeyError):
        ps.set_label(99, "x")


def test_button_for_picks_best_and_respects_min_n() -> None:
    kb = KnowledgeBase()
    for _ in range(4):
        kb.record_button("dialog", "A", "text_advanced")
    for _ in range(4):
        kb.record_button("dialog", "B", "nothing")
    kb.record_button("dialog", "B", "text_advanced")
    kb.record_button("dialog", "START", "text_advanced")  # only 1 trial
    assert kb.button_for("dialog", "text_advanced", ["A", "B", "START"]) == "A"
    assert kb.button_for("dialog", "text_advanced", ["START"]) is None
    assert kb.button_for("dialog", "text_advanced", ["START"], min_n=1) == "START"
    assert kb.button_for("dialog", "menu_opened", ["A", "B"]) in ("A", "B")
    assert kb.button_for("nowhere", "moved", ["A"]) is None


def test_button_for_tie_by_name() -> None:
    kb = KnowledgeBase()
    for b in ("B", "A"):
        kb.record_button("ow", b, "moved")
        kb.record_button("ow", b, "moved")
    assert kb.button_for("ow", "moved", ["B", "A"]) == "A"


def test_locomotion() -> None:
    kb = KnowledgeBase()
    assert kb.tile_px("gb") is None
    for px in (16, 16, 8, 16):
        kb.record_step("gb", px)
    kb.record_step("gba", 16)
    assert kb.tile_px("gb") == 16
    assert kb.tile_px("gba") == 16
    assert kb.tile_px("nds") is None


def test_best_action_without_and_with_ucb() -> None:
    kb = KnowledgeBase()
    assert kb.best_action("battle", ["x", "y"]) is None
    for r in (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0):
        kb.record_value("battle", "x", r)
    kb.record_value("battle", "y", 0.8)  # lower mean, but only one sample
    assert kb.best_action("battle", ["x", "y", "unseen"]) == "x"
    assert kb.best_action("battle", ["unseen"]) is None
    assert kb.best_action("battle", ["x", "y"], c=0.0) == "x"
    assert kb.best_action("battle", ["x", "y"], c=1.0) == "y"  # exploration bonus flips it


def test_patterns() -> None:
    kb = KnowledgeBase()
    assert kb.pattern_rate("p") == 0.5
    for ok in (True, True, True, False):
        kb.record_pattern("p", ok)
    assert kb.pattern_rate("p") == pytest.approx((3 + 1.0) / (4 + 2))
    assert kb.pattern_rate("p", prior_n=0) == pytest.approx(0.75)
    assert kb.pattern_rate("q", prior_n=4, prior_rate=0.25) == pytest.approx(0.25)


def _populated(seed: int = 0) -> KnowledgeBase:
    kb = KnowledgeBase()
    kb.record_button("c1", "A", "text_advanced")
    kb.record_button("c1", "A", "nothing")
    kb.record_button("c2", "UP", "moved")
    kb.record_step("gb", 16)
    kb.record_value("m", "fight", 0.1 + seed)
    kb.record_value("m", "fight", 0.7)
    kb.record_pattern("heal_before_boss", True)
    kb.modes.observe([0.1, 0.2, 0.3], 0.1)
    kb.credit("game_a", 1000 + seed, "ab" * 32)
    return kb


def test_json_roundtrip_and_sha_stable(tmp_path: Path) -> None:
    kb = _populated()
    s = kb.to_json()
    assert " " not in s.replace('"', "")  # compact separators
    kb2 = KnowledgeBase.from_json(s)
    assert kb2.to_json() == s
    assert kb2.sha256() == kb.sha256()
    p = tmp_path / "kb.json"
    kb.save(p)
    assert KnowledgeBase.load(p).sha256() == kb.sha256()
    assert json.loads(s)["schema"] == SCHEMA_VERSION


def test_sha_independent_of_insertion_order() -> None:
    a, b = KnowledgeBase(), KnowledgeBase()
    for ctx, btn in (("x", "A"), ("y", "B"), ("x", "B")):
        a.record_button(ctx, btn, "moved")
    for ctx, btn in (("x", "B"), ("x", "A"), ("y", "B")):
        b.record_button(ctx, btn, "moved")
    assert a.sha256() == b.sha256()


def test_floats_rounded_to_6_decimals() -> None:
    kb = KnowledgeBase()
    kb.record_value("c", "a", 1 / 3)
    assert json.loads(kb.to_json())["values"]["c"]["a"]["mean"] == 0.333333
    # re-serialising the rounded form is a fixed point
    assert KnowledgeBase.from_json(kb.to_json()).to_json() == kb.to_json()


def test_merge_commutative_in_content() -> None:
    a, b = _populated(0), _populated(1)
    b.record_button("c1", "B", "menu_opened")
    b.record_step("gba", 16)
    b.record_pattern("other", False)
    ab, ba = a.merge(b).to_dict(), b.merge(a).to_dict()
    for sec in ("buttons", "locomotion", "values", "patterns"):
        assert json.dumps(ab[sec], sort_keys=True) == json.dumps(ba[sec], sort_keys=True)
    merged = a.merge(b)
    assert merged.buttons["c1"]["A"].c == {"text_advanced": 2.0, "nothing": 2.0}
    assert merged.values["m"]["fight"].n == 4
    assert merged.patterns["heal_before_boss"].n == 2
    assert len(merged.provenance) == 2
    # inputs untouched
    assert a.buttons["c1"]["A"].c == {"text_advanced": 1.0, "nothing": 1.0}


def test_merge_prototypes() -> None:
    a, b = KnowledgeBase(), KnowledgeBase()
    a.modes.observe([0.0, 0.0], 0.1)
    a.modes.set_label(0, "menu")
    b.modes.observe([0.01, 0.0], 0.1)  # within MERGE_DIST*2 of a's
    b.modes.observe([5.0, 5.0], 0.1)  # far away -> kept, re-id'd
    b.modes.set_label(1, "map")
    m = a.merge(b).modes
    assert [p.id for p in m.entries] == [0, 2]
    assert m.entries[0].n == 2 and m.entries[0].label == "menu"
    assert m.entries[1].label == "map"
    assert 0.01 < MERGE_DIST * 2


def test_merge_prototype_label_conflict_keeps_larger_n() -> None:
    a, b = PrototypeSet(), PrototypeSet()
    a.observe([0.0], 1.0)
    a.set_label(0, "small")
    for _ in range(3):
        b.observe([0.0], 1.0)
    b.set_label(0, "big")
    assert a.merge(b).entries[0].label == "big"
    assert b.merge(a).entries[0].label == "big"
    # non-None beats None
    c = PrototypeSet()
    c.observe([0.0], 1.0)
    assert c.merge(a).entries[0].label == "small"


def test_subset() -> None:
    kb = _populated()
    sub = kb.subset({"buttons"})
    assert sub.buttons == kb.buttons
    assert sub.values == {} and sub.patterns == {} and sub.locomotion == {}
    assert sub.modes.entries == [] and sub.provenance == []
    assert sub.summary()["buttons"] == 2
    assert kb.subset(set()).to_json() == KnowledgeBase.empty().to_json()
    assert kb.subset(set(kb.to_dict()) - {"schema"}).sha256() == kb.sha256()
    with pytest.raises(ValueError):
        kb.subset({"nonsense"})


def test_version_check() -> None:
    d = _populated().to_dict()
    d["schema"] = SCHEMA_VERSION + 1
    with pytest.raises(ValueError):
        KnowledgeBase.from_json(json.dumps(d))
    with pytest.raises(ValueError):
        KnowledgeBase.from_json("{}")


def test_provenance_and_summary() -> None:
    kb = KnowledgeBase.empty()
    assert all(v == 0 for v in kb.summary().values())
    kb.credit("red", 123, "deadbeef")
    kb.credit("emerald", 456, kb.sha256())
    assert kb.provenance[0] == {"game": "red", "frames": 123, "kb_in_sha": "deadbeef"}
    assert [p["game"] for p in kb.provenance] == ["red", "emerald"]
    assert kb.summary()["provenance"] == 2
    assert KnowledgeBase.from_json(kb.to_json()).provenance == kb.provenance
