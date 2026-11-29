"""Swap a Pokemon between the PC boxes and the party through the real PC screens.

Gift Pokemon (Silph Co.'s Lapras) end up in the PC when the party was full, so a
campaign can own the only Surf-capable species without having it in the party.
``PCSwapController`` drives the native menus with ordinary key presses and never
writes RAM: success is only what ``gPlayerParty`` shows afterwards.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

from core.bridge.ffi_mgba import GBABridgeProtocol
from core.bridge.gba_structs import PartyPokemonStruct, decrypt_party_pokemon
from core.game_data import Game, load_symbols
from core.pc_storage import StoredMon, box_free_slots, current_box, stored_pokemon

HM_ITEMS = range(339, 347)
PARTY_SIZE = 6


class TmhmCatalog(Protocol):
    def tmhm_move(self, item_id: int) -> int: ...
    def can_learn_tmhm(self, species_id: int, item_id: int) -> bool: ...


# ---------------------------------------------------------------------------
# Selection (pure): who comes out of the PC and who goes in.

def hm_item_for_move(catalog: TmhmCatalog, inventory: Mapping[int, int], move_id: int) -> int | None:
    """Stocked TM/HM item (289..346) that teaches ``move_id``."""
    return next((item for item in range(289, 347)
                 if inventory.get(item, 0) > 0 and catalog.tmhm_move(item) == move_id), None)


def hm_items_for_moves(catalog: TmhmCatalog, moves: Sequence[int]) -> list[int]:
    """HM items (not TMs) that teach any of ``moves``: what the rest of the plan still needs."""
    wanted = set(moves)
    return [item for item in HM_ITEMS if catalog.tmhm_move(item) in wanted]


def party_can_learn(catalog: TmhmCatalog, party: Sequence[Mapping[str, Any]], item: int) -> bool:
    """Whether a party member could be taught ``item`` (mirrors ``request_required_move``)."""
    hm_moves = {catalog.tmhm_move(hm) for hm in HM_ITEMS}
    return any(not bool(mon.get("is_egg", False)) and catalog.can_learn_tmhm(int(mon["species"]), item)
               and any(int(move) not in hm_moves for move in mon["moves"]) for mon in party)


def select_pc_candidate(catalog: TmhmCatalog, item: int, stored: Sequence[StoredMon]) -> StoredMon | None:
    """The stored Pokemon to withdraw for ``item``: compatible, then the most experienced."""
    compatible = [mon for mon in stored if catalog.can_learn_tmhm(mon.species, item)]
    return min(compatible, key=lambda mon: (-mon.experience, mon.box, mon.slot), default=None)


def choose_deposit(catalog: TmhmCatalog, party: Sequence[Mapping[str, Any]],
                   needed_items: Sequence[int], needed_moves: Sequence[int]) -> int | None:
    """Party index to send to the PC so the target fits (None when the party has room).

    Never the lead (slot 0) nor the strongest member. A member that knows a move the plan still
    needs is the carrier of it and stays. Among the rest, prefer one that cannot learn any HM
    the plan still needs, then the lowest level.
    """
    if len(party) < PARTY_SIZE:
        return None
    strongest = max(range(len(party)), key=lambda index: (int(party[index]["level"]), -index))
    protected_moves = set(needed_moves)
    options: list[tuple[int, int, int]] = []
    for index, mon in enumerate(party):
        if index in (0, strongest) or bool(mon.get("is_egg", False)):
            continue
        if protected_moves & {int(move) for move in mon["moves"]}:
            continue
        learnable = sum(1 for item in needed_items if catalog.can_learn_tmhm(int(mon["species"]), item))
        options.append((learnable, int(mon["level"]), index))
    return min(options)[2] if options else None


# ---------------------------------------------------------------------------
# Controller: the native PC screens, driven by ordinary key presses.

# Task_PCMainMenu rows, PSS cursor areas and the shape of the box grid.
_WITHDRAW, _DEPOSIT = 0, 1
_AREA_BOX, _AREA_PARTY, _AREA_TITLE, _AREA_BUTTONS = 0, 1, 2, 3
_BOX_COLUMNS, _BOX_COUNT = 6, 14
_CANCEL_SLOT = 6  # party cursor position of the CANCEL button
_MENU_INPUT = 2  # Task_PCMainMenu data[0] while it waits for a choice
_MENU_MESSAGE = 3  # ... and while a refusal message waits for A
_FALLBACK_MENU = 0x0203ADE4  # menu.c sMenu (12 bytes); the symbol table also lists a 4-byte namesake
_TASKS = ("Task_PCMainMenu", "Task_MultichoiceMenu_HandleInput", "Task_PokeStorageMain", "Task_OnSelectedMon",
          "Task_DepositMenu", "Task_WithdrawMon", "Task_OnBPressed")


@dataclass(frozen=True)
class PCSwapRequest:
    """What to withdraw (and which party member to deposit first when the party is full)."""
    target_species: int
    target_pid: int | None = None
    deposit_pid: int | None = None
    # Player tile beside the PC as (map_group, map_num, x, y). Without it any running script on
    # the overworld counts as the session; with it only one at that tile does.
    stand: tuple[int, int, int, int] | None = None
    # Facing code of the player toward the PC (1 down, 2 up, 3 left, 4 right) for ``drive_start``.
    face: int | None = None
    # Standalone use: this controller turns toward the PC and presses A. Otherwise ``keys()`` stays
    # None until a session is running and the caller (the orchestrator) walks and presses A.
    drive_start: bool = False


@dataclass(frozen=True)
class PCSwapResult:
    success: bool
    reason: str
    frames: int = 0


@dataclass(frozen=True)
class _Seen:
    """One frame of RAM observation."""
    screen: str  # overworld | storage | other
    tasks: frozenset[str]
    state: int  # Task_PCMainMenu data[0]
    script: int
    ready: bool
    area: int
    pos: int
    option: int  # sCurrentBoxOption: 0 withdraw, 1 deposit
    box: int
    deposit_box: int
    cursor: int  # menu.c cursorPos of the open list
    text_waiting: bool
    party: tuple[tuple[int, int] | None, ...]  # (personality, species) per slot, None when empty

    @property
    def pids(self) -> tuple[int | None, ...]:
        return tuple(None if mon is None else mon[0] for mon in self.party)

    @property
    def occupied(self) -> int:
        return sum(1 for mon in self.party if mon is not None)


class PCSwapController:
    """Withdraw one stored Pokemon through the PC menus, depositing a party member first if needed.

    ``keys()`` returns the key mask for this frame (0 = wait), or None while the PC session has not
    begun and the caller still owns movement. Everything is observed in RAM (active tasks, cursors,
    party slots); nothing is written. Bounded by ``max_frames``, a no-change ``stuck_limit`` with
    B back-outs, and ``max_attempts`` sessions.
    """

    def __init__(self, bridge: GBABridgeProtocol, game: str = "firered", *, max_frames: int = 6000,
                 stuck_limit: int = 360, max_backouts: int = 4, max_attempts: int = 2,
                 pulse_frames: int = 2, release_frames: int = 6) -> None:
        if game != "firered":
            raise ValueError("PC swap is implemented for FireRed's storage screens only")
        symbols = load_symbols(cast(Game, game))
        self.bridge = bridge
        self.max_frames, self.stuck_limit = max_frames, stuck_limit
        self.max_backouts, self.max_attempts = max_backouts, max_attempts
        self.pulse_frames, self.release_frames = pulse_frames, release_frames
        self._addr = {name: symbols[name].address for name in
                      ("sCursorArea", "sCursorPosition", "sCurrentBoxOption", "sDepositBoxId", "sTextPrinters")}
        menu = symbols.get("sMenu")
        self._menu = menu.address if menu is not None and menu.size == 12 else _FALLBACK_MENU
        self._tasks = {symbols[name].address & ~1: name for name in _TASKS if name in symbols}
        self._overworld = symbols["CB2_Overworld"].address & ~1
        self._storage_callbacks = {symbol.address & ~1 for name, symbol in symbols.items()
                                   if name.startswith("CB2_") and "PokeStorage" in name}
        self.request: PCSwapRequest | None = None
        self.result: PCSwapResult | None = None
        self.started = False
        self.last_screen = ""
        self._begin = self._attempts = self._backouts = 0
        self._held = self._hold_left = self._release_left = 0
        self._await: tuple[int, tuple[int, int, int], int] | None = None
        self._signature: tuple[object, ...] = ()
        self._changed_at = 0

    # -- lifecycle ---------------------------------------------------------
    def begin(self, request: PCSwapRequest) -> None:
        self.cancel()
        self.request = request
        self._begin = self.bridge.frame_count

    def cancel(self) -> None:
        self.request, self.result, self.started, self.last_screen = None, None, False, ""
        self._attempts = self._backouts = 0
        self._held = self._hold_left = self._release_left = 0
        self._await, self._signature, self._changed_at = None, (), 0

    @property
    def active(self) -> bool:
        return self.request is not None and self.result is None

    def run(self, max_frames: int | None = None) -> PCSwapResult:
        """Standalone loop: advance frames until the swap succeeds or fails (bounded)."""
        if self.request is None:
            raise RuntimeError("begin() a request first")
        limit = self.max_frames if max_frames is None else max_frames
        start = self.bridge.frame_count
        while self.result is None:
            if self.bridge.frame_count - start >= limit:
                self._finish(False, "timeout" + (f" in {self.last_screen}" if self.last_screen else ""))
                break
            self.bridge.set_hardware_keys(self.keys() or 0)
            self.bridge.step_frame()
        self.bridge.set_hardware_keys(0)
        assert self.result is not None
        return self.result

    def _finish(self, success: bool, reason: str) -> None:
        self.result = PCSwapResult(success, reason, self.bridge.frame_count - self._begin)

    # -- RAM observation -----------------------------------------------------
    def _party(self) -> tuple[tuple[int, int] | None, ...]:
        """Raw party slots: the count byte is stale while the storage screen is open."""
        memory = self.bridge.memory_map
        slots: list[tuple[int, int] | None] = []
        for slot in range(PARTY_SIZE):
            mon = decrypt_party_pokemon(PartyPokemonStruct.from_buffer_copy(
                self.bridge.read_memory(memory.party + 100 * slot, 100)))
            slots.append((int(mon["pid"]), int(mon["species"]))
                         if mon["valid_checksum"] and int(mon["species"]) > 0 else None)
        return tuple(slots)

    def _text_waiting(self) -> bool:
        base = self._addr["sTextPrinters"]
        return any(self.bridge.read_u8(base + 36 * window + 0x1B) != 0
                   and self.bridge.read_u8(base + 36 * window + 0x1C) in (1, 2, 3) for window in range(32))

    def observe(self) -> _Seen:
        bridge, memory = self.bridge, self.bridge.memory_map
        callback = bridge.read_u32(memory.main + 4) & ~1
        screen = ("overworld" if callback == self._overworld else
                  ("storage" if callback in self._storage_callbacks else "other"))
        names: set[str] = set()
        state = 0
        for slot in range(16):
            address = memory.tasks + 40 * slot
            if bridge.read_u8(address + 4):
                name = self._tasks.get(bridge.read_u32(address) & ~1)
                if name is not None:
                    names.add(name)
                    if name == "Task_PCMainMenu":
                        state = bridge.read_u16(address + 8)
        return _Seen(screen, frozenset(names), state, bridge.read_u8(memory.script + 1), bridge.is_hardware_ready(),
                     bridge.read_u8(self._addr["sCursorArea"]), bridge.read_u8(self._addr["sCursorPosition"]),
                     bridge.read_u8(self._addr["sCurrentBoxOption"]), current_box(bridge) or 0,
                     bridge.read_u8(self._addr["sDepositBoxId"]), bridge.read_u8(self._menu + 2),
                     self._text_waiting(), self._party())

    # -- key output ----------------------------------------------------------
    def _press(self, key: int, release: int | None = None) -> int:
        self._held, self._hold_left = key, self.pulse_frames - 1
        self._release_left = self.release_frames if release is None else release
        return key

    def _move(self, key: int, seen: _Seen, timeout: int = 24) -> int:
        """A cursor key; further input waits until the cursor/box observably changes (or times out)."""
        self._await = (self.bridge.frame_count, (seen.area, seen.pos, seen.box), timeout)
        return self._press(key, 8)

    def keys(self) -> int | None:
        request = self.request
        if request is None or self.result is not None:
            return None
        if self._hold_left:
            self._hold_left -= 1
            return self._held
        if self._release_left:
            self._release_left -= 1
            return 0
        frame = self.bridge.frame_count
        if self.started and frame - self._begin >= self.max_frames:
            self._finish(self._target_slot(self.observe()) is not None, f"timeout in {self.last_screen}")
            return 0
        seen = self.observe()
        in_pc = (seen.screen == "storage"
                 or bool({"Task_PCMainMenu", "Task_MultichoiceMenu_HandleInput"} & seen.tasks)
                 or (seen.screen == "overworld" and seen.script != 0 and self._at_stand()))
        if not self.started:
            if not in_pc:
                return self._start_key(seen) if request.drive_start else None
            self.started, self._begin, self._changed_at = True, frame, frame
        carried = self._target_slot(seen) is not None
        if self._await is not None:
            since, cursor, timeout = self._await
            limit = timeout * (3 if seen.area == _AREA_TITLE else 1)
            if (seen.area, seen.pos, seen.box) != cursor or frame - since >= limit:
                self._await = None
            else:
                return 0
        if not in_pc and seen.screen == "overworld" and seen.script == 0 and seen.ready:
            return self._closed(carried)
        signature = (seen.screen, seen.tasks, seen.state, seen.script, seen.area, seen.pos, seen.box,
                     seen.cursor, seen.party, seen.text_waiting)
        if signature != self._signature:
            self._signature, self._changed_at = signature, frame
        elif frame - self._changed_at >= self.stuck_limit:
            self._changed_at = frame
            self._backouts += 1
            if self._backouts > self.max_backouts:
                self._finish(carried, f"stuck in {self.last_screen}" + (" (withdrawn)" if carried else ""))
                return 0
            return self._press(self.bridge.KEY_B, 20)
        key = self._decide(seen, carried)
        return 0 if key is None else key

    # -- policy --------------------------------------------------------------
    def _at_stand(self) -> bool:
        request = self.request
        if request is None or request.stand is None:
            return True
        coords = self.bridge.get_player_coords_and_map()
        return (coords["map_group"], coords["map_num"], coords["x"], coords["y"]) == request.stand

    def _start_key(self, seen: _Seen) -> int:
        """Face the PC and press A (standalone use)."""
        request = self.request
        assert request is not None
        if not (seen.screen == "overworld" and seen.script == 0 and seen.ready):
            return 0
        if request.face is not None:
            player = self.bridge.read_u8(self.bridge.memory_map.avatar + 5)
            if player < 16 and int(self.bridge.get_object_events()[player].facingDirection) & 15 != request.face:
                return self._press({1: self.bridge.KEY_DOWN, 2: self.bridge.KEY_UP,
                                    3: self.bridge.KEY_LEFT, 4: self.bridge.KEY_RIGHT}[request.face], 12)
        return self._press(self.bridge.KEY_A, 30)

    def _target_slot(self, seen: _Seen) -> int | None:
        request = self.request
        assert request is not None
        for slot, mon in enumerate(seen.party):
            if mon is not None and (mon[0] == request.target_pid if request.target_pid is not None
                                    else mon[1] == request.target_species):
                return slot
        return None

    def _closed(self, carried: bool) -> int:
        """Back on the plain overworld after a session: judged by the party; one more try if cut short."""
        if carried:
            self._finish(True, "withdrawn")
        elif self._attempts + 1 < self.max_attempts:
            self._attempts += 1
            self.started, self._await, self._backouts, self._signature = False, None, 0, ()
        else:
            self._finish(False, "pc_closed_without_withdraw")
        return 0

    def _decide(self, seen: _Seen, carried: bool) -> int | None:
        bridge = self.bridge
        request = self.request
        assert request is not None
        tasks = seen.tasks
        if seen.screen == "overworld":
            if "Task_PCMainMenu" in tasks:
                self.last_screen = "pc_main_menu"
                if seen.state != _MENU_INPUT:
                    return self._press(bridge.KEY_A, 8) if seen.text_waiting or seen.state == _MENU_MESSAGE else 0
                if carried:
                    return self._press(bridge.KEY_B, 20)  # back to the "Which PC?" list
                want = _WITHDRAW
                if seen.occupied >= PARTY_SIZE:
                    if request.deposit_pid is None or request.deposit_pid not in seen.pids:
                        self._finish(False, "party_full_no_deposit_target")
                        return 0
                    want = _DEPOSIT
                if seen.cursor == want:
                    return self._press(bridge.KEY_A, 20)
                return self._press(bridge.KEY_DOWN if seen.cursor < want else bridge.KEY_UP, 10)
            if "Task_MultichoiceMenu_HandleInput" in tasks:
                self.last_screen = "pc_choice"
                if carried:
                    return self._press(bridge.KEY_B, 20)  # LOG OFF
                return self._press(bridge.KEY_A, 20) if seen.cursor == 0 else self._press(bridge.KEY_UP, 10)
            self.last_screen = "pc_dialog"
            return self._press(bridge.KEY_A, 8)  # booted-up / accessed texts and fades
        if seen.screen != "storage":
            return 0
        if "Task_OnBPressed" in tasks:
            self.last_screen = "continue_prompt"  # always NO: back to the main menu
            return self._press(bridge.KEY_A, 20) if seen.cursor == 1 else self._press(bridge.KEY_DOWN, 10)
        if "Task_OnSelectedMon" in tasks:
            self.last_screen = "mon_menu"  # STORE / WITHDRAW is the first row
            return self._press(bridge.KEY_A, 20) if seen.cursor == 0 else self._press(bridge.KEY_UP, 10)
        if "Task_DepositMenu" in tasks:
            self.last_screen = "deposit_box"
            return self._deposit_box_key(seen)
        if "Task_PokeStorageMain" in tasks:
            return self._storage_key(seen, carried)
        return 0  # fades and move animations

    def _deposit_box_key(self, seen: _Seen) -> int:
        """Confirm the offered box unless it is full, else step right to the next one with room."""
        free = box_free_slots(self.bridge, seen.deposit_box)
        if free is None or free > 0:
            return self._press(self.bridge.KEY_A, 20)
        return self._move(self.bridge.KEY_RIGHT, seen, 40)

    def _storage_key(self, seen: _Seen, carried: bool) -> int:
        bridge = self.bridge
        request = self.request
        assert request is not None
        if seen.option == _DEPOSIT:
            self.last_screen = "deposit_party"
            deposit = request.deposit_pid
            if deposit is None or deposit not in seen.pids or seen.occupied < PARTY_SIZE:
                return self._press(bridge.KEY_B, 24)  # done (or nothing to do): leave the screen
            return self._party_key(seen, seen.pids.index(deposit))
        if seen.option == _WITHDRAW:
            self.last_screen = "withdraw_box"
            if carried or seen.occupied >= PARTY_SIZE:
                return self._press(bridge.KEY_B, 24)
            return self._box_key(seen)
        return self._press(bridge.KEY_B, 24)

    def _party_key(self, seen: _Seen, index: int) -> int:
        """Party panel: slot 0 on the left, slots 1-5 down the right column, CANCEL last."""
        bridge = self.bridge
        if seen.area != _AREA_PARTY:
            return self._move(bridge.KEY_LEFT, seen)
        pos = seen.pos
        if pos == index:
            return self._press(bridge.KEY_A, 20)
        if index == 0:
            return self._move(bridge.KEY_UP if pos == _CANCEL_SLOT else bridge.KEY_LEFT, seen)
        if pos == 0:
            return self._move(bridge.KEY_RIGHT, seen)
        return self._move(bridge.KEY_DOWN if pos < index else bridge.KEY_UP, seen)

    def _box_key(self, seen: _Seen) -> int:
        """Cursor to the target's box and slot (6x5 grid; boxes change from the title bar)."""
        bridge = self.bridge
        request = self.request
        assert request is not None
        located = [mon for mon in stored_pokemon(bridge)
                   if (mon.pid == request.target_pid if request.target_pid is not None
                       else mon.species == request.target_species)]
        if not located:
            self._finish(False, "target_not_in_pc")
            return 0
        target = located[0]
        if seen.box != target.box:
            if seen.area == _AREA_TITLE:
                forward = (target.box - seen.box) % _BOX_COUNT
                return self._move(bridge.KEY_RIGHT if forward <= _BOX_COUNT // 2 else bridge.KEY_LEFT, seen, 40)
            return self._move(bridge.KEY_UP, seen)  # rows up to the title bar
        if seen.area == _AREA_TITLE:
            return self._move(bridge.KEY_DOWN, seen)
        if seen.area != _AREA_BOX:
            return self._move(bridge.KEY_UP if seen.area == _AREA_BUTTONS else bridge.KEY_DOWN, seen)
        row, column = divmod(seen.pos, _BOX_COLUMNS)
        want_row, want_column = divmod(target.slot, _BOX_COLUMNS)
        if row != want_row:
            return self._move(bridge.KEY_DOWN if row < want_row else bridge.KEY_UP, seen)
        if column != want_column:
            return self._move(bridge.KEY_RIGHT if column < want_column else bridge.KEY_LEFT, seen)
        return self._press(bridge.KEY_A, 20)
