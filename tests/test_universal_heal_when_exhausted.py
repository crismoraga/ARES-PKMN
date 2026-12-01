"""Cristal, Ruta 32 (universal-cristal-live, 15M frames in ONE battle): the agent never reached the Pokemon Center.

Party = fainted Totodile (0 PP everywhere) + Togepi 3/19 (Growl/Charm only) against a wild Ekans that keeps the
player 'wrapped' ("No puedes huir!"). The own battle policy answers "wild + very low HP + nothing able to fight
-> run to heal" every single turn; fleeing is impossible, no turn is spent that changes anything and nothing
ever noticed the failed escapes, so the battle (and the heal trip) never ended.

Fix: a failed flee is counted per battle; after RUN_FAIL_LIMIT failures the agent stops asking for 'run' for
RUN_COOLDOWN_TURNS turns (own policy AND brain view) and fights on, so the fight (or a blackout, which also
restores the team at a Pokemon Center) ends. Synthetic, no emulator."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ares_u.universal.agent import RUN_COOLDOWN_TURNS, RUN_FAIL_LIMIT, UniversalAgent
from ares_u.universal.knowledge import KnowledgeBase
from ares_u.universal.model import BattleInfo, MenuInfo, MonInfo, MoveInfo, ScreenInfo, Snapshot

MAIN_OPTIONS = ("LUCHA", "PKMN", "MOCHILA", "ESC")
MOVES_MENU = MenuInfo(cursor_row=13, cursor_col=7, options=("GRUÑIDO", "ENCANTO", "-", "-"), selected=0,
                      kind="battle_moves", positions=((13, 8), (14, 8), (15, 8), (16, 8)))
MAIN_MENU = MenuInfo(cursor_row=14, cursor_col=7, options=MAIN_OPTIONS, selected=0, kind="battle_main",
                     positions=((14, 8), (14, 16), (16, 8), (16, 16)))


def move(name: str, power: int, pp: int, kind: str = "normal") -> MoveInfo:
    return MoveInfo(1, name, kind, power, 100, pp, 20)


TOTODILE = MonInfo(158, 158, "TOTODILE", 56, 0, 172, ("water",), "",
                   (move("CUCHILLADA", 70, 0), move("MALICIOSO", 0, 0), move("FURIA", 20, 0),
                    move("HIDRO BOMBA", 120, 0, "water")))
TOGEPI = MonInfo(175, 175, "TOGEPI", 5, 3, 19, ("normal",), "", (move("GRUÑIDO", 0, 11), move("ENCANTO", 0, 20)))
EKANS = MonInfo(23, 23, "EKANS", 4, 17, 17, ("poison",), "", (move("REPETICION", 15, 12),))


class FakeAdapter:
    """Records the buttons; the screen is never re-read (navigate_to stops when there is no menu)."""
    key = "cristal"
    generation = 2
    frame_count = 0

    def __init__(self) -> None:
        self.pressed: list[str] = []

    def press(self, button: str, hold: int = 4, release: int = 8) -> None:
        self.pressed.append(button)

    def wait(self, frames: int) -> None:
        pass

    def screen(self) -> ScreenInfo:
        return ScreenInfo(lines=(), textbox=False, prompt=False, menu=None)

    def find_move_in_text(self, text: str) -> None:
        return None

    def effectiveness_phrases(self) -> list[tuple[str, float]]:
        return []


def snapshot(menu: MenuInfo | None, lines: tuple[str, ...] = ()) -> Snapshot:
    screen = ScreenInfo(lines=lines, textbox=bool(lines), prompt=False, menu=menu, rows=lines)
    battle = BattleInfo(kind="wild", me=TOGEPI, enemy=EKANS, active_index=1)
    return Snapshot(frame=0, map=(10, 1), x=17, y=16, facing="down", mode="battle", screen=screen,
                    party=(TOTODILE, TOGEPI), battle=battle, badges=1, money=67, bag=(), event_flags=0, dex_owned=2)


def make_agent(tmp_path: Path) -> tuple[UniversalAgent, FakeAdapter]:
    kb = KnowledgeBase.empty(tmp_path / "kb.json")
    for label, meaning in (("LUCHA", "fight"), ("PKMN", "pokemon"), ("MOCHILA", "bag"), ("ESC", "run")):
        kb.learn_menu(label, meaning, "cristal")
    adapter = FakeAdapter()
    agent = UniversalAgent(adapter, kb, run_id="t", run_dir=tmp_path / "run", publish=False,  # type: ignore[arg-type]
                           use_brain=False)
    return agent, adapter


def play_turn(agent: UniversalAgent, adapter: FakeAdapter) -> str:
    """One battle turn against a trapping foe: main menu -> choice -> 'No puedes huir!' text -> main menu."""
    before = len(adapter.pressed)
    agent.tick += 40  # the fake never advances the clock: keep the 30-tick probe wait out of the way
    agent.battle_tick(snapshot(MAIN_MENU))
    agent.tick += 1
    choice = agent.turn_choice.kind if agent.turn_choice is not None else "?"
    assert len(adapter.pressed) > before
    if choice == "run":
        agent.battle_tick(snapshot(None, ("No puedes huir!",)))   # the text box between the two menus
    else:
        agent.battle_tick(snapshot(MOVES_MENU))                   # FIGHT opens the move list
    return str(choice)


def test_failed_escapes_stop_the_run_loop(tmp_path: Path) -> None:
    agent, adapter = make_agent(tmp_path)
    kinds = [play_turn(agent, adapter) for _ in range(RUN_FAIL_LIMIT + 4)]
    assert kinds[0] == "run"                       # the first attempt is still right: heal trip
    assert agent.battle is not None and agent.battle["run_failed"] >= RUN_FAIL_LIMIT
    assert "run" not in kinds[RUN_FAIL_LIMIT + 1:], kinds   # then it fights on instead of fleeing for ever
    assert kinds.count("run") <= RUN_FAIL_LIMIT + 1, kinds


def test_flee_is_retried_after_the_cooldown(tmp_path: Path) -> None:
    agent, adapter = make_agent(tmp_path)
    kinds = [play_turn(agent, adapter) for _ in range(RUN_FAIL_LIMIT + RUN_COOLDOWN_TURNS + 3)]
    assert kinds.count("run") >= RUN_FAIL_LIMIT + 1, kinds  # the trap may wear off: ask again later
    assert "move" in kinds, kinds


def test_choose_without_failures_still_flees_to_heal(tmp_path: Path) -> None:
    agent, _ = make_agent(tmp_path)
    agent.on_battle_start(snapshot(MAIN_MENU))
    choice: Any = agent.choose(snapshot(MAIN_MENU))
    assert choice.kind == "run"


def test_blocked_run_is_hidden_from_the_brain_view(tmp_path: Path) -> None:
    agent, _ = make_agent(tmp_path)
    snap = snapshot(MAIN_MENU)
    agent.on_battle_start(snap)
    assert agent.battle_view(snap).can_run is True
    assert agent.battle is not None
    agent.battle["run_failed"] = RUN_FAIL_LIMIT
    agent.battle["run_fail_turn"] = agent.battle["turns"]
    assert agent.battle_view(snap).can_run is False
    assert agent.choose(snap).kind == "move"


def test_a_new_battle_starts_with_a_clean_slate(tmp_path: Path) -> None:
    agent, _ = make_agent(tmp_path)
    snap = snapshot(MAIN_MENU)
    agent.on_battle_start(snap)
    assert agent.battle is not None
    agent.battle["run_failed"] = 5
    agent.on_battle_start(snap)
    assert agent.battle["run_failed"] == 0
    assert agent.choose(snap).kind == "run"
