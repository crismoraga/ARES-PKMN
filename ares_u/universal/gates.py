"""Badge-gated exits: a guard that pushes the player back is a door locked until the next badge.

Gen 1 Route 23 (and the Victory Road gates, the closed Viridian Gym) have guards that open a dialog
when the player steps on a trigger cell and then force a step back. The agent cannot read the badge
requirement, but it can see the signature: a walk that ends in a dialog and leaves the player no
further than where the walk started (or back in the map it came from), with no battle following.
The exit the agent was heading for (a warp, a map connection, or the map's frontier) becomes *locked*
for the current badge count: it is worth nothing in exploration and route planning until
``snap.badges`` increases. Pure bookkeeping (no emulator), so it is unit-testable.
"""
from __future__ import annotations

from typing import Any

from .model import DELTAS, Direction, MapKey

Cell = tuple[int, int]
ExitKey = tuple[Any, ...]     # ("warp", map, cell) | ("conn", map, direction) | ("coverage", map)
DIALOG_WINDOW = 120           # ticks between the dialog opening and the player being handed back
WALK_WINDOW = 2               # the dialog must open this many ticks after a walk step at most
CONFIRM_FRAMES = 240          # no battle may start this long after hand-back (trainers talk first)
STRIKES_TO_LOCK = 2           # push-backs of the same exit (same badge count) before it is locked


class GateTracker:
    def __init__(self) -> None:
        self.locked: dict[ExitKey, int] = {}      # exit -> badge count when it turned us away
        self.pending: dict[str, Any] | None = None
        self.strikes: dict[ExitKey, list[int]] = {}   # exit -> [badge count, push-backs seen]

    # ---- queries
    def is_locked(self, key: ExitKey, badges: int) -> bool:
        count = self.locked.get(key)
        return count is not None and badges <= count

    def unlock_expired(self, badges: int) -> list[ExitKey]:
        gone = [k for k, count in self.locked.items() if badges > count]
        for key in gone:
            del self.locked[key]
        return gone

    # ---- events
    def strike(self, key: ExitKey, badges: int) -> bool:
        """Count a push-back of ``key``; True once it happened ``STRIKES_TO_LOCK`` times at this badge count.

        A guard turns the player back every time it is tried again; a story cutscene (a tutorial, an
        NPC that walks the player a step back) only plays once. One push-back is not enough to
        close an exit, or the way to the next town gets locked by its own introduction event."""
        strikes = self.__dict__.setdefault("strikes", {})  # tracker pickled before strikes existed
        record = strikes.get(key)
        if record is None or record[0] != badges:
            record = strikes[key] = [badges, 0]
        record[1] += 1
        return bool(record[1] >= STRIKES_TO_LOCK)

    def lock(self, key: ExitKey, badges: int) -> bool:
        if self.locked.get(key) == badges:
            return False
        self.locked[key] = badges
        return True

    def dialog_started(self, key: MapKey, start: Cell, direction: Direction, tick: int, badges: int,
                       walk_tick: int, interacted: bool, exit_key: ExitKey | None) -> None:
        """A text box opened right after a walk step (not after pressing A on something)."""
        self.pending = None
        if interacted or exit_key is None or tick - walk_tick > WALK_WINDOW:
            return
        self.pending = {"map": key, "cell": start, "dir": direction, "tick": tick, "badges": badges,
                        "exit": exit_key, "ended": None}

    def cancel(self) -> None:
        self.pending = None

    def dialog_ended(self, key: MapKey, cell: Cell, tick: int, frame: int) -> None:
        """Player back in control on the same map and no further along than the walk start: arm it."""
        pending = self.pending
        if pending is None or pending["ended"] is not None:
            return
        if tick - pending["tick"] > DIALOG_WINDOW or key != pending["map"]:
            self.pending = None
            return
        dx, dy = DELTAS[pending["dir"]]
        ahead = (cell[0] - pending["cell"][0]) * dx + (cell[1] - pending["cell"][1]) * dy
        if ahead <= 0:
            pending["ended"] = frame   # kept pending: a trainer's battle may still follow (cancel)
        else:
            self.pending = None        # the player is further along: an ordinary dialog

    def confirmed(self, frame: int) -> dict[str, Any] | None:
        """The armed push-back, once no battle started within ``CONFIRM_FRAMES``."""
        pending = self.pending
        if pending is None or pending["ended"] is None or frame - pending["ended"] < CONFIRM_FRAMES:
            return None
        self.pending = None
        return pending

    def map_changed(self, new_key: MapKey, came_from: MapKey | None, tick: int) -> dict[str, Any] | None:
        """The dialog was followed by a map change straight back to the previous map."""
        pending = self.pending
        self.pending = None
        if pending is None or tick - pending["tick"] > DIALOG_WINDOW:
            return None
        if new_key == pending["map"] or came_from is None or new_key != came_from:
            return None
        return pending
