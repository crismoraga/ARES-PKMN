"""PC swap: Surf needs Lapras, which a full party sent to the PC (Sabrina -> Mansion stall).

Synthetic, no ROM: candidate selection from the PC, the deposit choice when the party is
full, the planner directive (only when needed) and the controller's key logic against a
small simulation of the native PC screens (RAM-backed, same task/cursor addresses).
"""
from __future__ import annotations

import struct
from typing import Any

import pytest

from core.bridge.ffi_mgba import FIRERED_MEMORY, GBAMemoryReader
from core.bridge.gba_structs import encrypt_party_pokemon
from core.game_data import load_symbols
from core.pc_storage import BOX_MON_SIZE, BOX_SLOTS, BOXES_OFFSET, StoredMon, stored_pokemon
from core.pc_swap import (PCSwapController, PCSwapRequest, choose_deposit, hm_item_for_move, hm_items_for_moves,
                          party_can_learn, select_pc_candidate)
from core.planner.htn_planner import HTNCampaignPlanner

LAPRAS, ZUBAT, PARAS, DODUO, EXEGGCUTE = 131, 41, 46, 84, 102
BEEDRILL, RATTATA, BUTTERFREE, PIDGEY, CLEFAIRY, VENUSAUR = 15, 19, 12, 16, 35, 3
CUT, SURF, STRENGTH = 15, 57, 70
HM_CUT, HM_SURF, HM_STRENGTH, HM_FLASH = 339, 341, 342, 343
TACKLE, GROWL = 33, 45


class FakeCatalog:
    """TM/HM tables of the three HMs the plan needs (item -> move, species that learn it)."""
    moves = {HM_CUT: CUT, 340: 19, HM_SURF: SURF, HM_STRENGTH: STRENGTH, HM_FLASH: 148, 344: 249, 345: 127, 346: 291}
    learners = {HM_CUT: {VENUSAUR, BEEDRILL, RATTATA}, HM_SURF: {LAPRAS}, HM_STRENGTH: {VENUSAUR, LAPRAS, CLEFAIRY}}

    def tmhm_move(self, item_id: int) -> int:
        return self.moves.get(item_id, 0)

    def can_learn_tmhm(self, species_id: int, item_id: int) -> bool:
        return species_id in self.learners.get(item_id, set())


def party_mon(species: int, level: int, pid: int, moves: tuple[int, ...] = (TACKLE, GROWL, 0, 0)) -> dict[str, Any]:
    return {"species": species, "level": level, "pid": pid, "moves": list(moves), "is_egg": False}


def stored(species: int, box: int, slot: int, experience: int = 1000, pid: int = 0) -> StoredMon:
    return StoredMon(box, slot, species, pid or species * 100 + slot, experience, (TACKLE,))


FULL_PARTY = [party_mon(VENUSAUR, 62, 1, (TACKLE, CUT, 0, 0)), party_mon(BEEDRILL, 12, 2), party_mon(RATTATA, 11, 3),
              party_mon(BUTTERFREE, 12, 4), party_mon(PIDGEY, 11, 5), party_mon(CLEFAIRY, 12, 6)]


# --- selection ---------------------------------------------------------------------------------

def test_candidate_must_be_able_to_learn_the_move_and_prefers_experience() -> None:
    catalog = FakeCatalog()
    pc = [stored(ZUBAT, 0, 0), stored(PARAS, 0, 1), stored(LAPRAS, 2, 7, experience=500), stored(CLEFAIRY, 0, 3, 9000)]
    assert select_pc_candidate(catalog, HM_SURF, pc) == pc[2]  # only Lapras can learn Surf
    assert select_pc_candidate(catalog, HM_STRENGTH, pc) == pc[3]  # most experienced of the compatible
    assert select_pc_candidate(catalog, HM_SURF, [stored(ZUBAT, 0, 0), stored(DODUO, 0, 1)]) is None
    assert select_pc_candidate(catalog, HM_SURF, []) is None


def test_hm_item_lookup_requires_stock() -> None:
    catalog = FakeCatalog()
    assert hm_item_for_move(catalog, {HM_SURF: 1}, SURF) == HM_SURF
    assert hm_item_for_move(catalog, {HM_SURF: 0}, SURF) is None
    assert hm_item_for_move(catalog, {HM_CUT: 1}, SURF) is None
    assert hm_items_for_moves(catalog, [SURF, STRENGTH]) == [HM_SURF, HM_STRENGTH]


def test_party_can_learn_needs_a_replaceable_slot() -> None:
    catalog = FakeCatalog()
    assert not party_can_learn(catalog, FULL_PARTY, HM_SURF)
    assert party_can_learn(catalog, [*FULL_PARTY[:5], party_mon(LAPRAS, 20, 9)], HM_SURF)
    only_hms = [party_mon(LAPRAS, 12, 6, (CUT, SURF, STRENGTH, 148))]
    assert not party_can_learn(catalog, only_hms, HM_SURF)  # four HMs: nothing may be forgotten


def test_party_with_room_deposits_nobody() -> None:
    assert choose_deposit(FakeCatalog(), FULL_PARTY[:5], [HM_SURF], [SURF]) is None


def test_full_party_deposits_the_weakest_member_that_no_hm_needs() -> None:
    catalog = FakeCatalog()
    # Needed: Cut, Surf, Strength. Rattata (11) learns Cut and Pidgey (11) learns none: Pidgey goes.
    index = choose_deposit(catalog, FULL_PARTY, [HM_CUT, HM_SURF, HM_STRENGTH], [CUT, SURF, STRENGTH])
    assert index == 4 and FULL_PARTY[index]["species"] == PIDGEY


def test_deposit_never_takes_the_lead_the_strongest_or_a_move_carrier() -> None:
    catalog = FakeCatalog()
    party = [party_mon(VENUSAUR, 30, 1), party_mon(BEEDRILL, 5, 2, (CUT, 0, 0, 0)), party_mon(RATTATA, 40, 3),
             party_mon(BUTTERFREE, 20, 4), party_mon(PIDGEY, 21, 5), party_mon(CLEFAIRY, 22, 6)]
    # Beedrill (5) carries Cut, Rattata (40) is the strongest, Venusaur leads: Butterfly (20) is the weakest left.
    assert choose_deposit(catalog, party, [], [CUT]) == 3
    # Nobody expendable: only the lead and a carrier.
    assert choose_deposit(catalog, [party_mon(VENUSAUR, 50, 1)] + [party_mon(BEEDRILL, 5, i, (CUT, 0, 0, 0))
                                                                  for i in range(2, 7)], [], [CUT]) is None


def test_deposit_falls_back_to_a_member_that_learns_a_needed_hm() -> None:
    catalog = FakeCatalog()
    party = [party_mon(VENUSAUR, 50, 1)] + [party_mon(CLEFAIRY, 10 + i, 10 + i) for i in range(5)]
    # Every member could learn Strength; the lowest level still goes.
    assert choose_deposit(catalog, party, [HM_STRENGTH], [STRENGTH]) == 1


# --- planner directive --------------------------------------------------------------------------

ANCHOR = {"x": 11, "y": 2, "map_group": 14, "map_num": 6, "map_name": "SaffronCity_PokemonCenter_1F",
          "script": "PokemonCenter_PC", "npc_local_id": 0, "face_direction": 2, "pc_xy": (11, 1)}


class StubBridge:
    frame_count = 5000

    def __init__(self, inventory: dict[int, int]) -> None:
        self.inventory = inventory

    def get_inventory(self) -> dict[int, int]:
        return self.inventory


@pytest.fixture(scope="module")
def planner() -> HTNCampaignPlanner:
    return HTNCampaignPlanner()


@pytest.fixture
def swap_planner(planner: HTNCampaignPlanner, monkeypatch: pytest.MonkeyPatch) -> HTNCampaignPlanner:
    monkeypatch.setattr(planner, "_rom_catalog", FakeCatalog())
    monkeypatch.setattr(planner, "_nearest_center", lambda bridge, completed, anchor: (dict(ANCHOR), 73.0, 0, True))
    monkeypatch.setattr("core.planner.htn_planner.stored_pokemon",
                        lambda bridge: [stored(ZUBAT, 0, 0), stored(LAPRAS, 0, 4, pid=777)])
    planner.pc_swap_cooldown_until = 0
    return planner


def _task(planner: HTNCampaignPlanner) -> Any:
    return next(task for task in planner.milestones if task.milestone_id == "MANSION_SECRET_KEY")


def _directive(planner: HTNCampaignPlanner, inventory: dict[int, int], party: list[dict[str, Any]]) -> dict[str, Any] | None:
    return planner._pc_swap_directive(StubBridge(inventory), _task(planner), [SURF], party, frozenset({"GYM_6_SABRINA"}))  # type: ignore[arg-type]


def test_directive_withdraws_lapras_and_deposits_when_the_party_is_full(swap_planner: HTNCampaignPlanner) -> None:
    directive = _directive(swap_planner, {HM_SURF: 1}, FULL_PARTY)
    assert directive is not None
    assert directive["mode"] == "PC_SWAP" and directive["milestone"] == "MANSION_SECRET_KEY"
    assert directive["dest"] == (14, 6, (11, 2)) and directive["face_direction"] == 2 and directive["action"] == "walk"
    plan = directive["pc_swap"]
    assert (plan["target_species"], plan["target_pid"], plan["box"], plan["slot"]) == (LAPRAS, 777, 0, 4)
    assert plan["deposit_pid"] == 5  # Pidgey: weakest member that needs no HM


def test_directive_without_a_deposit_when_the_party_has_room(swap_planner: HTNCampaignPlanner) -> None:
    directive = _directive(swap_planner, {HM_SURF: 1}, FULL_PARTY[:5])
    assert directive is not None and directive["pc_swap"]["deposit_pid"] is None


def test_no_directive_when_a_party_member_can_already_learn_it(swap_planner: HTNCampaignPlanner) -> None:
    party = FULL_PARTY[:5] + [party_mon(LAPRAS, 20, 9)]
    assert _directive(swap_planner, {HM_SURF: 1}, party) is None  # TEACH_FIELD_MOVE handles it


def test_no_directive_without_the_stocked_hm_or_a_compatible_stored_species(
        swap_planner: HTNCampaignPlanner, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _directive(swap_planner, {HM_CUT: 1}, FULL_PARTY) is None
    monkeypatch.setattr("core.planner.htn_planner.stored_pokemon", lambda bridge: [stored(ZUBAT, 0, 0), stored(PARAS, 0, 1)])
    assert _directive(swap_planner, {HM_SURF: 1}, FULL_PARTY) is None  # campaign_blocked stays the fallback


def test_no_directive_during_the_cooldown_or_when_nobody_can_be_deposited(swap_planner: HTNCampaignPlanner) -> None:
    swap_planner.pc_swap_cooldown_until = StubBridge.frame_count + 1
    assert _directive(swap_planner, {HM_SURF: 1}, FULL_PARTY) is None
    swap_planner.pc_swap_cooldown_until = 0
    carriers = [party_mon(VENUSAUR, 60, 1)] + [party_mon(BEEDRILL, 10, 10 + i, (CUT, 0, 0, 0)) for i in range(5)]
    assert _directive(swap_planner, {HM_SURF: 1}, carriers) is None


def test_pc_anchor_is_the_walkable_tile_below_the_pc_of_a_pokemon_center(planner: HTNCampaignPlanner) -> None:
    anchor = planner._pc_anchor("ViridianCity_PokemonCenter_1F", (5, 4))
    assert anchor is not None
    assert (anchor["x"], anchor["y"], anchor["face_direction"], anchor["pc_xy"]) == (11, 2, 2, (11, 1))
    assert planner._pc_anchor("ViridianForest", (1, 0)) is None  # no PC there


# --- controller against a simulation of the PC screens -----------------------------------------

SYMBOLS = load_symbols("firered")
EWRAM, IWRAM = 0x02000000, 0x03000000
STORAGE = 0x02029314
KEY_A, KEY_B, KEY_RIGHT, KEY_LEFT, KEY_UP, KEY_DOWN = 1, 2, 16, 32, 64, 128


def _sym(name: str) -> int:
    return SYMBOLS[name].address


class PCSim(GBAMemoryReader):
    """RAM-backed FireRed bridge whose PC screens react to key edges like the native ones."""

    def __init__(self, party: list[dict[str, Any]], boxes: dict[tuple[int, int], dict[str, Any]]) -> None:
        self.ewram, self.iwram = bytearray(0x40000), bytearray(0x8000)
        super().__init__(False, self._ram_read, self._ram_write)
        self.keys = 0
        self.slots: list[dict[str, Any] | None] = [*party] + [None] * (6 - len(party))
        self.boxes = dict(boxes)
        self.box = 0
        self.screen = "field"
        self.cursor = {"choice": 0, "menu": 0, "selmon": 0, "bprompt": 1}
        self.area, self.pos, self.option, self.deposit_box = 0, 0, 0, 0
        self.lock = 0
        self.pending_box: int | None = None
        self.after = "choice"
        self.writes: list[int] = []
        self.sync()

    # RAM plumbing
    def _ram_read(self, address: int, size: int) -> bytes:
        base, buffer = (EWRAM, self.ewram) if address < IWRAM else (IWRAM, self.iwram)
        return bytes(buffer[address - base:address - base + size])

    def _ram_write(self, address: int, data: bytes) -> None:
        self.writes.append(address)
        base, buffer = (EWRAM, self.ewram) if address < IWRAM else (IWRAM, self.iwram)
        buffer[address - base:address - base + len(data)] = data

    def poke(self, address: int, data: bytes) -> None:
        base, buffer = (EWRAM, self.ewram) if address < IWRAM else (IWRAM, self.iwram)
        buffer[address - base:address - base + len(data)] = data

    def get_player_coords_and_map(self) -> dict[str, int]:
        return {"x": 11, "y": 2, "z": 3, "map_group": 14, "map_num": 6, "tile_transition_state": 0}

    def set_hardware_keys(self, key_mask: int) -> None:
        self.keys = key_mask

    def get_inventory(self) -> dict[int, int]:
        return {}

    # world state
    def occupied(self) -> int:
        return sum(1 for mon in self.slots if mon is not None)

    def sync(self) -> None:
        memory = self.memory_map
        for index in range(6):
            mon = self.slots[index]
            self.poke(memory.party + 100 * index, bytes(encrypt_party_pokemon(mon)) if mon else bytes(100))
        # The count byte only follows the party when the PC main menu is up (like the game).
        if self.screen in ("field", "menu", "choice"):
            self.compact_count = self.occupied()
            self.poke(memory.party_count, bytes([self.compact_count]))
        self.poke(STORAGE_POINTER, struct.pack("<I", STORAGE))
        self.poke(STORAGE, bytes([self.box]))
        for box in range(14):
            for slot in range(BOX_SLOTS):
                mon = self.boxes.get((box, slot))
                raw = bytes(encrypt_party_pokemon(mon))[:BOX_MON_SIZE] if mon else bytes(BOX_MON_SIZE)
                self.poke(STORAGE + BOXES_OFFSET + (box * BOX_SLOTS + slot) * BOX_MON_SIZE, raw)
        callback = {"field": "CB2_Overworld", "menu": "CB2_Overworld", "choice": "CB2_Overworld", "dialog": "CB2_Overworld",
                    "menu_full": "CB2_Overworld"}.get(self.screen, "CB2_PokeStorage")
        self.poke(memory.main + 4, struct.pack("<I", _sym(callback) | 1))
        tasks = {"choice": ("Task_MultichoiceMenu_HandleInput", 0), "menu": ("Task_PCMainMenu", 2),
                 "menu_full": ("Task_PCMainMenu", 3), "storage": ("Task_PokeStorageMain", 0),
                 "selmon": ("Task_OnSelectedMon", 0), "depositbox": ("Task_DepositMenu", 0),
                 "bprompt": ("Task_OnBPressed", 0), "moving": ("Task_WithdrawMon", 0)}
        for slot in range(16):
            self.poke(memory.tasks + 40 * slot + 4, b"\0")
        if self.screen in tasks:
            name, state = tasks[self.screen]
            self.poke(memory.tasks + 4, b"\1")
            self.poke(memory.tasks, struct.pack("<I", _sym(name) | 1))
            self.poke(memory.tasks + 8, struct.pack("<H", state))
        self.poke(memory.objects + 0x18, bytes([2]))  # the player faces up, toward the PC
        script = {"field": 0, "dialog": 2}.get(self.screen, 1)
        self.poke(memory.script + 1, bytes([script]))
        cursor = {"choice": "choice", "menu": "menu", "menu_full": "menu", "selmon": "selmon", "bprompt": "bprompt"}
        self.poke(_sym("sMenu") + 2, bytes([self.cursor.get(cursor.get(self.screen, ""), 0)]))
        self.poke(_sym("sCursorArea"), bytes([self.area]))
        self.poke(_sym("sCursorPosition"), bytes([self.pos]))
        self.poke(_sym("sCurrentBoxOption"), bytes([self.option]))
        self.poke(_sym("sDepositBoxId"), bytes([self.deposit_box]))

    # the game
    def step_frame(self) -> None:
        pressed = self.keys & ~getattr(self, "_previous", 0)
        self._previous = self.keys
        if self.lock:
            self.lock -= 1
            if self.lock == 0 and self.pending_box is not None:
                self.box, self.pending_box = self.pending_box, None
        elif pressed:
            self.on_key(pressed)
        self.sync()
        self._frame_count += 1

    def on_key(self, key: int) -> None:
        screen = self.screen
        if screen == "field":
            if key & KEY_A:
                self.screen, self.after = "dialog", "choice"  # "Booted up the PC."
        elif screen == "dialog":
            if key & KEY_A:
                self.screen = self.after
        elif screen == "choice":
            row = self.cursor["choice"]
            if key & KEY_B:
                self.screen = "field"
            elif key & KEY_DOWN:
                self.cursor["choice"] = min(3, row + 1)
            elif key & KEY_UP:
                self.cursor["choice"] = max(0, row - 1)
            elif key & KEY_A and row == 0:
                self.screen, self.after = "dialog", "menu"  # the "accessed" texts, as one
            elif key & KEY_A:
                self.screen = "field"
        elif screen in ("menu", "menu_full"):
            self.on_menu_key(key)
        elif screen == "storage":
            self.on_storage_key(key)
        elif screen == "selmon":
            row = self.cursor["selmon"]
            if key & KEY_DOWN:
                self.cursor["selmon"] = min(4, row + 1)
            elif key & KEY_UP:
                self.cursor["selmon"] = max(0, row - 1)
            elif key & KEY_B or (key & KEY_A and row != 0):
                self.screen = "storage"
            elif key & KEY_A:
                if self.option == 1:
                    self.screen = "depositbox"
                else:
                    self.withdraw_selected()
        elif screen == "depositbox":
            if key & KEY_A:
                free = [s for s in range(BOX_SLOTS) if (self.deposit_box, s) not in self.boxes]
                if free:
                    self.boxes[(self.deposit_box, free[0])] = self.slots[self.pos]  # type: ignore[assignment]
                    self.slots[self.pos] = None
                    self.screen = "storage"
            elif key & KEY_RIGHT:
                self.deposit_box = (self.deposit_box + 1) % 14
        elif screen == "bprompt":
            row = self.cursor["bprompt"]
            if key & (KEY_UP | KEY_DOWN):
                self.cursor["bprompt"] = 1 - row
            elif key & KEY_A:
                if row == 1:  # NO: leave the screens, the game compacts the party
                    self.slots = [mon for mon in self.slots if mon] + [None] * (6 - self.occupied())
                    self.screen = "menu"
                else:
                    self.screen = "storage"

    def on_menu_key(self, key: int) -> None:
        if self.screen == "menu_full":
            if key & (KEY_A | KEY_B):
                self.screen = "menu"
            return
        row = self.cursor["menu"]
        if key & KEY_B:
            self.screen = "choice"
        elif key & KEY_DOWN:
            self.cursor["menu"] = min(4, row + 1)
        elif key & KEY_UP:
            self.cursor["menu"] = max(0, row - 1)
        elif key & KEY_A and row == 0:
            if self.occupied() >= 6:
                self.screen = "menu_full"
            else:
                self.screen, self.option, self.area, self.pos = "storage", 0, 0, 0
        elif key & KEY_A and row == 1:
            self.screen, self.option, self.area, self.pos = "storage", 1, 1, 0
            self.deposit_box = self.box

    def on_storage_key(self, key: int) -> None:
        if key & KEY_B:
            self.screen, self.cursor["bprompt"] = "bprompt", 1
            return
        move = key & (KEY_UP | KEY_DOWN | KEY_LEFT | KEY_RIGHT)
        if move:
            self.lock = 6
            if self.area == 1:
                self.move_in_party(move)
            elif self.area == 2:
                if move & (KEY_LEFT | KEY_RIGHT):
                    step = 1 if move & KEY_RIGHT else -1
                    self.pending_box, self.lock = (self.box + step) % 14, 20  # the byte changes after the scroll
                elif move & KEY_DOWN:
                    self.area, self.pos = 0, 2
            else:
                row, column = divmod(self.pos, 6)
                if move & KEY_UP:
                    if row == 0:
                        self.area = 2
                    else:
                        self.pos -= 6
                elif move & KEY_DOWN and row < 4:
                    self.pos += 6
                elif move & KEY_LEFT and column > 0:
                    self.pos -= 1
                elif move & KEY_RIGHT and column < 5:
                    self.pos += 1
        elif key & KEY_A:
            mon = self.slots[self.pos] if self.area == 1 and self.pos < 6 else self.boxes.get((self.box, self.pos))
            if mon is not None and self.area in (0, 1):
                self.screen, self.cursor["selmon"] = "selmon", 0

    def move_in_party(self, move: int) -> None:
        if self.pos == 0 and move & KEY_RIGHT:
            self.pos = 1
        elif self.pos > 0 and move & KEY_LEFT:
            self.pos = 0
        elif self.pos > 0 and move & KEY_DOWN:
            self.pos = self.pos + 1 if self.pos < 6 else 0
        elif self.pos > 0 and move & KEY_UP:
            self.pos -= 1

    def withdraw_selected(self) -> None:
        free = [i for i, mon in enumerate(self.slots) if mon is None]
        if free:
            self.slots[free[0]] = self.boxes.pop((self.box, self.pos))
        self.screen = "storage"


STORAGE_POINTER = 0x03005010


def _sim(party: list[dict[str, Any]], lapras_at: tuple[int, int] = (0, 4)) -> tuple[PCSim, dict[str, Any]]:
    lapras = _full_mon(LAPRAS, 25, 0x7A7A7A)
    boxes = {(0, 0): _full_mon(ZUBAT, 8, 0x1111), (0, 1): _full_mon(PARAS, 20, 0x2222), lapras_at: lapras}
    return PCSim([_full_mon(m["species"], m["level"], 0x100 + int(m["pid"])) for m in party], boxes), lapras


def _full_mon(species: int, level: int, pid: int) -> dict[str, Any]:
    return {"species": species, "pid": pid, "otid": 777, "level": level, "hp": 50, "maxHP": 50, "attack": 30,
            "defense": 30, "speed": 30, "spAttack": 30, "spDefense": 30, "moves": [33, 0, 0, 0],
            "pp": [35, 0, 0, 0], "ivs": [15] * 6, "evs": [0] * 6, "friendship": 70, "is_egg": False,
            "experience": 100 * level}


def _request(lapras: dict[str, Any], deposit: dict[str, Any] | None) -> PCSwapRequest:
    return PCSwapRequest(LAPRAS, int(lapras["pid"]), None if deposit is None else int(deposit["pid"]),
                         stand=(14, 6, 11, 2), face=2, drive_start=True)


def _party_species(sim: PCSim) -> list[int]:
    return [int(mon["species"]) for mon in sim.slots if mon]


def test_stored_pokemon_reports_box_and_slot_for_the_controller() -> None:
    sim, lapras = _sim(FULL_PARTY[:3], lapras_at=(5, 17))
    found = [mon for mon in stored_pokemon(sim) if mon.species == LAPRAS]
    assert [(mon.box, mon.slot, mon.pid) for mon in found] == [(5, 17, lapras["pid"])]


def test_withdraws_into_a_party_with_room_without_depositing() -> None:
    sim, lapras = _sim(FULL_PARTY[:3])
    controller = PCSwapController(sim, "firered")
    controller.begin(_request(lapras, None))
    result = controller.run()
    assert result.success and result.reason == "withdrawn"
    assert _party_species(sim) == [VENUSAUR, BEEDRILL, RATTATA, LAPRAS] and sim.screen == "field"
    assert (0, 4) not in sim.boxes and (0, 0) in sim.boxes


def test_full_party_deposits_the_chosen_member_first_then_withdraws() -> None:
    sim, lapras = _sim(FULL_PARTY)
    victim = sim.slots[4]
    assert victim is not None and victim["species"] == PIDGEY
    controller = PCSwapController(sim, "firered")
    controller.begin(_request(lapras, victim))
    result = controller.run()
    assert result.success, result
    assert sorted(_party_species(sim)) == sorted([VENUSAUR, BEEDRILL, RATTATA, BUTTERFREE, CLEFAIRY, LAPRAS])
    assert PIDGEY not in _party_species(sim) and sim.screen == "field"
    assert any(mon["species"] == PIDGEY for mon in sim.boxes.values())  # the deposit landed in the PC
    assert result.frames < 4000


@pytest.mark.parametrize("box, slot", [(0, 0), (0, 29), (5, 17), (12, 6), (7, 24)])
def test_finds_the_target_in_any_box_and_slot(box: int, slot: int) -> None:
    sim, lapras = _sim(FULL_PARTY[:5], lapras_at=(box, slot))
    controller = PCSwapController(sim, "firered")
    controller.begin(_request(lapras, None))
    assert controller.run().success
    assert LAPRAS in _party_species(sim)


def test_deposit_picks_the_right_party_slot_for_every_index() -> None:
    for index in range(1, 6):
        sim, lapras = _sim(FULL_PARTY)
        victim = sim.slots[index]
        assert victim is not None
        controller = PCSwapController(sim, "firered")
        controller.begin(_request(lapras, victim))
        assert controller.run().success
        assert all(mon is None or mon["pid"] != victim["pid"] for mon in sim.slots)


def test_full_party_without_a_deposit_target_fails_with_a_reason() -> None:
    sim, lapras = _sim(FULL_PARTY)
    controller = PCSwapController(sim, "firered")
    controller.begin(_request(lapras, None))
    result = controller.run()
    assert not result.success and result.reason == "party_full_no_deposit_target"
    assert LAPRAS not in _party_species(sim)


def test_target_missing_from_the_pc_fails() -> None:
    sim, lapras = _sim(FULL_PARTY[:3])
    sim.boxes.pop((0, 4))
    sim.sync()
    controller = PCSwapController(sim, "firered", max_attempts=1)
    controller.begin(_request(lapras, None))
    result = controller.run()
    assert not result.success and result.reason == "target_not_in_pc"


@pytest.mark.parametrize("stuck_limit, reason", [(40, "stuck in pc_dialog"), (10_000, "timeout in pc_dialog")])
def test_controller_is_bounded_when_the_game_never_answers_and_never_writes_ram(
        monkeypatch: pytest.MonkeyPatch, stuck_limit: int, reason: str) -> None:
    sim, lapras = _sim(FULL_PARTY[:3])
    monkeypatch.setattr(sim, "on_key", lambda key: None)  # frozen game: no key ever has an effect
    sim.screen = "dialog"
    sim.sync()
    controller = PCSwapController(sim, "firered", stuck_limit=stuck_limit, max_backouts=2)
    controller.begin(_request(lapras, None))
    result = controller.run(max_frames=900)
    assert not result.success and result.reason == reason and result.frames <= 900
    assert not sim.writes  # the controller only presses keys


def test_idle_until_the_pc_session_runs_when_the_caller_drives_the_start() -> None:
    sim, lapras = _sim(FULL_PARTY[:3])
    controller = PCSwapController(sim, "firered")
    controller.begin(PCSwapRequest(LAPRAS, int(lapras["pid"]), None, stand=(14, 6, 11, 2)))  # not drive_start
    for _ in range(30):
        assert controller.keys() is None
        sim.step_frame()
    sim.screen = "dialog"  # the orchestrator pressed A at the PC
    sim.sync()
    assert controller.keys() is not None and controller.started


def test_a_script_elsewhere_is_not_a_pc_session() -> None:
    sim, lapras = _sim(FULL_PARTY[:3])
    controller = PCSwapController(sim, "firered")
    controller.begin(PCSwapRequest(LAPRAS, int(lapras["pid"]), None, stand=(1, 1, 3, 3)))
    sim.screen = "dialog"  # an NPC dialog at another tile
    sim.sync()
    assert controller.keys() is None and not controller.started


def test_emerald_is_rejected() -> None:
    sim, _ = _sim(FULL_PARTY[:3])
    with pytest.raises(ValueError):
        PCSwapController(sim, "emerald")


def test_memory_map_matches_the_sim_addresses() -> None:
    assert FIRERED_MEMORY.tasks == 0x03005090 and FIRERED_MEMORY.party_count == 0x02024029
