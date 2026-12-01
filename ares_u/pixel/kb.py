"""Game-agnostic knowledge base for the pixel-only agent.

Everything here is learned from experience and keyed by strings / vectors the agent itself produces. There is no
game-specific content (species, moves, maps, type charts). The base is JSON-serialisable, canonical (stable sha256),
mergeable across runs (commutative for counts / stats) and sliceable by section for ablations.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
MERGE_DIST = 0.05  # per-dimension; two prototypes closer than MERGE_DIST * dim are fused on merge
SECTIONS = ("buttons", "modes", "locomotion", "values", "patterns", "provenance")


@dataclass
class Stat:
    """Online running mean / variance (Welford)."""

    n: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def add(self, x: float) -> None:
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    @property
    def var(self) -> float:
        """Unbiased sample variance (0 with fewer than two samples)."""
        return self.m2 / (self.n - 1) if self.n > 1 else 0.0

    def merge(self, other: Stat) -> Stat:
        """Parallel Welford; returns a new Stat."""
        n = self.n + other.n
        if n == 0:
            return Stat()
        d = other.mean - self.mean
        mean = self.mean + d * other.n / n
        m2 = self.m2 + other.m2 + d * d * self.n * other.n / n
        return Stat(n, mean, m2)

    def ucb(self, c: float, total: int) -> float:
        """mean + c * sqrt(ln(total) / n); +inf when unseen."""
        if self.n == 0:
            return math.inf
        return self.mean + c * math.sqrt(math.log(max(total, 1)) / self.n)

    def to_dict(self) -> dict[str, Any]:
        return {"n": self.n, "mean": self.mean, "m2": self.m2}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Stat:
        return cls(int(d["n"]), float(d["mean"]), float(d["m2"]))


@dataclass
class Counts:
    """Dirichlet-style outcome counts."""

    c: dict[str, float] = field(default_factory=dict)

    def add(self, outcome: str, w: float = 1.0) -> None:
        self.c[outcome] = self.c.get(outcome, 0.0) + w

    @property
    def total(self) -> float:
        return sum(self.c.values())

    def prob(self, outcome: str, prior: float = 0.5) -> float:
        """Smoothed probability (pseudo-count ``prior`` for the outcome and for its complement)."""
        return (self.c.get(outcome, 0.0) + prior) / (self.total + 2.0 * prior)

    def top(self) -> str | None:
        """Most frequent outcome (ties by name), or None when empty."""
        if not self.c:
            return None
        return min(self.c, key=lambda k: (-self.c[k], k))

    def merge(self, other: Counts) -> Counts:
        out = Counts(dict(self.c))
        for k, v in other.c.items():
            out.add(k, v)
        return out


@dataclass
class Prototype:
    id: int
    centroid: list[float]
    n: int = 1
    label: str | None = None


def _dist(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


@dataclass
class PrototypeSet:
    """Online nearest-centroid clustering of screen-feature vectors (modes)."""

    entries: list[Prototype] = field(default_factory=list)

    def _next_id(self) -> int:
        return max((p.id for p in self.entries), default=-1) + 1

    def get(self, pid: int) -> Prototype | None:
        return next((p for p in self.entries if p.id == pid), None)

    def classify(self, vec: list[float], threshold: float) -> tuple[int | None, float]:
        """Nearest prototype of equal length. The id is None when none lies within ``threshold``; the distance
        is inf when there is no comparable prototype at all."""
        best: Prototype | None = None
        bd = math.inf
        for p in self.entries:
            if len(p.centroid) != len(vec):
                continue
            d = _dist(p.centroid, vec)
            if d < bd:
                best, bd = p, d
        if best is None or bd > threshold:
            return None, bd
        return best.id, bd

    def observe(self, vec: list[float], threshold: float) -> int:
        """Assign ``vec`` to the nearest prototype (running-mean update) or create a new one."""
        pid, _ = self.classify(vec, threshold)
        if pid is None:
            pid = self._next_id()
            self.entries.append(Prototype(pid, [float(x) for x in vec]))
            return pid
        p = self.get(pid)
        assert p is not None
        p.n += 1
        p.centroid = [m + (x - m) / p.n for m, x in zip(p.centroid, vec)]
        return pid

    def set_label(self, pid: int, label: str | None) -> None:
        p = self.get(pid)
        if p is None:
            raise KeyError(pid)
        p.label = label

    def merge(self, other: PrototypeSet) -> PrototypeSet:
        """Append ``other`` re-id'd, then fuse any pair closer than MERGE_DIST * dim."""
        out = PrototypeSet([Prototype(p.id, list(p.centroid), p.n, p.label) for p in self.entries])
        for p in other.entries:
            out.entries.append(Prototype(out._next_id(), list(p.centroid), p.n, p.label))
        i = 0
        while i < len(out.entries):
            a = out.entries[i]
            j = i + 1
            while j < len(out.entries):
                b = out.entries[j]
                if len(a.centroid) == len(b.centroid) and _dist(a.centroid, b.centroid) < MERGE_DIST * len(a.centroid):
                    n = a.n + b.n
                    a.centroid = [(x * a.n + y * b.n) / n for x, y in zip(a.centroid, b.centroid)]
                    if a.label is None or (b.label is not None and b.label != a.label and b.n > a.n):
                        a.label = b.label
                    a.n = n
                    del out.entries[j]
                else:
                    j += 1
            i += 1
        return out

    def to_list(self) -> list[dict[str, Any]]:
        return [{"id": p.id, "centroid": p.centroid, "n": p.n, "label": p.label} for p in self.entries]

    @classmethod
    def from_list(cls, rows: list[dict[str, Any]]) -> PrototypeSet:
        return cls([Prototype(int(r["id"]), [float(x) for x in r["centroid"]], int(r["n"]), r.get("label"))
                    for r in rows])


def _round(o: Any) -> Any:
    if isinstance(o, float):
        return round(o, 6)
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v) for v in o]
    return o


_EMPTY: dict[str, Any] = {"buttons": {}, "modes": [], "locomotion": {"tile_px": {}}, "values": {},
                          "patterns": {}, "provenance": []}


class KnowledgeBase:
    def __init__(self) -> None:
        self.buttons: dict[str, dict[str, Counts]] = {}
        self.modes = PrototypeSet()
        self.locomotion: dict[str, Counts] = {}  # platform family -> Counts of pixel step sizes
        self.values: dict[str, dict[str, Stat]] = {}
        self.patterns: dict[str, Stat] = {}
        self.provenance: list[dict[str, Any]] = []

    @classmethod
    def empty(cls) -> KnowledgeBase:
        return cls()

    # -- buttons -------------------------------------------------------------------------------------------------
    def record_button(self, context: str, button: str, outcome: str) -> None:
        self.buttons.setdefault(context, {}).setdefault(button, Counts()).add(outcome)

    def button_for(self, context: str, outcome: str, buttons: list[str], min_n: int = 2) -> str | None:
        """Button with the highest smoothed P(outcome) among those tried at least ``min_n`` times (ties by name)."""
        best: tuple[float, str] | None = None
        for b in buttons:
            cnt = self.buttons.get(context, {}).get(b)
            if cnt is None or cnt.total < min_n:
                continue
            key = (-cnt.prob(outcome), b)
            if best is None or key < best:
                best = key
        return None if best is None else best[1]

    # -- locomotion ----------------------------------------------------------------------------------------------
    def record_step(self, platform: str, px: int) -> None:
        self.locomotion.setdefault(platform, Counts()).add(str(int(px)))

    def tile_px(self, platform: str) -> int | None:
        cnt = self.locomotion.get(platform)
        top = cnt.top() if cnt else None
        return None if top is None else int(top)

    # -- values --------------------------------------------------------------------------------------------------
    def record_value(self, context: str, action: str, reward: float) -> None:
        self.values.setdefault(context, {}).setdefault(action, Stat()).add(reward)

    def best_action(self, context: str, actions: list[str], c: float = 0.0) -> str | None:
        """Highest mean reward (plus a UCB bonus when c > 0) among seen actions; None if none was seen."""
        seen = self.values.get(context, {})
        stats = {a: seen[a] for a in actions if a in seen and seen[a].n > 0}
        if not stats:
            return None
        total = sum(s.n for s in stats.values())
        return min(stats, key=lambda a: (-(stats[a].ucb(c, total) if c > 0 else stats[a].mean), a))

    # -- patterns ------------------------------------------------------------------------------------------------
    def record_pattern(self, name: str, success: bool) -> None:
        self.patterns.setdefault(name, Stat()).add(1.0 if success else 0.0)

    def pattern_rate(self, name: str, prior_n: float = 2, prior_rate: float = 0.5) -> float:
        s = self.patterns.get(name, Stat())
        if s.n + prior_n <= 0:
            return prior_rate
        return (s.mean * s.n + prior_n * prior_rate) / (s.n + prior_n)

    # -- provenance ----------------------------------------------------------------------------------------------
    def credit(self, game: str, frames: int, kb_in_sha: str) -> None:
        self.provenance.append({"game": game, "frames": int(frames), "kb_in_sha": kb_in_sha})

    # -- serialisation -------------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION,
            "buttons": {c: {b: dict(v.c) for b, v in bs.items()} for c, bs in self.buttons.items()},
            "modes": self.modes.to_list(),
            "locomotion": {"tile_px": {p: dict(v.c) for p, v in self.locomotion.items()}},
            "values": {c: {a: s.to_dict() for a, s in acts.items()} for c, acts in self.values.items()},
            "patterns": {n: s.to_dict() for n, s in self.patterns.items()},
            "provenance": [dict(p) for p in self.provenance],
        }

    def to_json(self) -> str:
        return json.dumps(_round(self.to_dict()), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> KnowledgeBase:
        if d.get("schema") != SCHEMA_VERSION:
            raise ValueError(f"unsupported KB schema {d.get('schema')!r}, expected {SCHEMA_VERSION}")
        kb = cls()
        kb.buttons = {c: {b: Counts({k: float(x) for k, x in v.items()}) for b, v in bs.items()}
                      for c, bs in d.get("buttons", {}).items()}
        kb.modes = PrototypeSet.from_list(d.get("modes", []))
        kb.locomotion = {p: Counts({k: float(x) for k, x in v.items()})
                         for p, v in d.get("locomotion", {}).get("tile_px", {}).items()}
        kb.values = {c: {a: Stat.from_dict(s) for a, s in acts.items()} for c, acts in d.get("values", {}).items()}
        kb.patterns = {n: Stat.from_dict(s) for n, s in d.get("patterns", {}).items()}
        kb.provenance = [dict(p) for p in d.get("provenance", [])]
        return kb

    @classmethod
    def from_json(cls, s: str) -> KnowledgeBase:
        return cls.from_dict(json.loads(s))

    def sha256(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> KnowledgeBase:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    # -- combination ---------------------------------------------------------------------------------------------
    def merge(self, other: KnowledgeBase) -> KnowledgeBase:
        """New KB combining both: counts summed, Stats merged, prototypes fused, provenance concatenated."""
        out = KnowledgeBase()
        for src in (self, other):
            for ctx, bs in src.buttons.items():
                for b, cnt in bs.items():
                    dst = out.buttons.setdefault(ctx, {}).setdefault(b, Counts())
                    dst.c = dst.merge(cnt).c
            for p, cnt in src.locomotion.items():
                dst = out.locomotion.setdefault(p, Counts())
                dst.c = dst.merge(cnt).c
            for ctx, acts in src.values.items():
                for a, st in acts.items():
                    out.values.setdefault(ctx, {})[a] = out.values.get(ctx, {}).get(a, Stat()).merge(st)
            for n, st in src.patterns.items():
                out.patterns[n] = out.patterns.get(n, Stat()).merge(st)
        out.modes = self.modes.merge(other.modes)
        out.provenance = [dict(p) for p in self.provenance + other.provenance]
        return out

    def subset(self, sections: set[str]) -> KnowledgeBase:
        """Keep only the named sections (others empty); used for ablations."""
        unknown = sections - set(SECTIONS)
        if unknown:
            raise ValueError(f"unknown sections: {sorted(unknown)}")
        full = self.to_dict()
        keep = {k: (v if k in sections or k == "schema" else _EMPTY[k]) for k, v in full.items()}
        return KnowledgeBase.from_dict(keep)

    def summary(self) -> dict[str, int]:
        return {
            "buttons": sum(len(bs) for bs in self.buttons.values()),
            "modes": len(self.modes.entries),
            "locomotion": len(self.locomotion),
            "values": sum(len(a) for a in self.values.values()),
            "patterns": len(self.patterns),
            "provenance": len(self.provenance),
        }
