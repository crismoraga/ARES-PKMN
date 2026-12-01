"""Universal player: the Rojo -> Cristal transfer table (frames / actions / wasted per milestone)."""
from __future__ import annotations

from scripts.ares_u_universal import transfer_table


def test_transfer_table_ratios_and_missing_milestones() -> None:
    with_kb = {"milestones": {"starter": {"frame": 10_000, "actions": 100, "wasted": 5},
                              "violet": {"frame": 500_000, "actions": 9_000, "wasted": 800}}}
    without = {"milestones": {"starter": {"frame": 20_000, "actions": 300, "wasted": 40}}}
    rows = transfer_table(with_kb, without, ("starter", "violet", "zephyr_badge"))
    assert rows[2] == "| starter | 10,000 | 20,000 | 2.00 | 100 / 300 | 5 / 40 |"
    assert rows[3] == "| violet | 500,000 | - | - | 9,000 / - | 800 / - |"   # control never got there
    assert rows[4].startswith("| zephyr_badge | - | - | - |")
