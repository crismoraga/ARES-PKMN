"""Badge-gated exits: guard push-back detection, lock and unlock on the next badge (no emulator)."""
from ares_u.universal.gates import CONFIRM_FRAMES, DIALOG_WINDOW, GateTracker

ROUTE22 = (1, 33)
GATE = (1, 34)
ROUTE23 = (1, 35)
NORTH = ("conn", ROUTE23, "up")


def start(g: GateTracker, tick: int = 100, walk_tick: int = 99, interacted: bool = False, exit_key=NORTH) -> None:
    # walked up from (5, 20); a text box opened on the next walk step
    g.dialog_started(ROUTE23, (5, 20), "up", tick, 1, walk_tick, interacted, exit_key)


def test_push_back_locks_the_exit_until_next_badge() -> None:
    g = GateTracker()
    start(g)
    g.dialog_ended(ROUTE23, (5, 20), 110, frame=1000)          # handed back to the walk's start cell
    assert g.confirmed(1000 + CONFIRM_FRAMES - 1) is None     # a trainer's battle could still start
    pushed = g.confirmed(1000 + CONFIRM_FRAMES)
    assert pushed is not None and pushed["exit"] == NORTH and pushed["badges"] == 1
    assert g.lock(pushed["exit"], pushed["badges"])
    assert g.is_locked(NORTH, 1)
    assert not g.is_locked(NORTH, 2)                           # the next badge reopens it
    assert not g.is_locked(("conn", ROUTE23, "down"), 1)       # other exits are unaffected
    assert not g.lock(NORTH, 1)                                # not registered twice
    assert g.unlock_expired(1) == []
    assert g.unlock_expired(2) == [NORTH]
    assert NORTH not in g.locked


def test_push_back_behind_the_start_cell_counts() -> None:
    g = GateTracker()
    start(g)
    g.dialog_ended(ROUTE23, (5, 21), 110, frame=0)             # one step further back than the start
    assert g.confirmed(CONFIRM_FRAMES) is not None


def test_battle_after_the_dialog_is_not_a_guard() -> None:
    g = GateTracker()
    start(g)
    g.dialog_ended(ROUTE23, (5, 20), 110, frame=0)
    g.cancel()                                                 # a trainer battle started: the agent cancels
    assert g.confirmed(10 * CONFIRM_FRAMES) is None


def test_forced_return_to_previous_map_locks_the_exit() -> None:
    g = GateTracker()
    exit_key = ("warp", GATE, (3, 0))
    g.dialog_started(GATE, (3, 4), "up", 50, 1, 49, False, exit_key)
    pushed = g.map_changed(ROUTE22, ROUTE22, tick=60)
    assert pushed is not None and pushed["exit"] == exit_key
    # a map change to some third map, or after the window, is not a push-back
    g.dialog_started(GATE, (3, 4), "up", 50, 1, 49, False, exit_key)
    assert g.map_changed(ROUTE23, ROUTE22, tick=60) is None
    g.dialog_started(GATE, (3, 4), "up", 50, 1, 49, False, exit_key)
    assert g.map_changed(ROUTE22, ROUTE22, tick=50 + DIALOG_WINDOW + 1) is None


def test_ordinary_dialogs_are_not_pushbacks() -> None:
    g = GateTracker()
    start(g, interacted=True)                                  # pressed A on a sign / NPC
    assert g.pending is None
    start(g, walk_tick=90)                                     # no walk step right before the text
    assert g.pending is None
    start(g, exit_key=None)                                    # not heading for an exit
    assert g.pending is None
    start(g)
    g.dialog_ended(ROUTE23, (5, 18), 110, frame=0)             # player moved on past the trigger
    assert g.pending is None and g.confirmed(10 * CONFIRM_FRAMES) is None
    start(g)
    g.dialog_ended(ROUTE22, (5, 20), 110, frame=0)             # a different map
    assert g.pending is None
    start(g)
    g.dialog_ended(ROUTE23, (5, 20), 100 + DIALOG_WINDOW + 5, frame=0)   # too late
    assert g.pending is None


def test_one_pushback_is_a_cutscene_two_are_a_guard() -> None:
    g = GateTracker()
    assert not g.strike(NORTH, 0)                              # tutorial/cutscene seen once: exit stays open
    assert g.strike(NORTH, 0)                                  # the same exit turned us away again: a guard
    g = GateTracker()
    assert not g.strike(NORTH, 0)
    assert not g.strike(NORTH, 1)                              # a badge in between resets the count
    assert g.strike(NORTH, 1)
    assert not g.strike(("conn", ROUTE23, "down"), 1)          # exits are counted separately
