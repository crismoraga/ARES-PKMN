"""League training of a champion: PPO from the best E1 checkpoint against a PFSP-weighted league.

The league (AlphaStar-style, Vinyals et al. 2019) holds

* the *training* archetypes (``ares_u.league.archetypes``; the held-out ones are never added),
* frozen E1 personalities (PPO seeds, BC, BC->PPO, PPO-with-IDs, DQN),
* frozen snapshots of the main agent (``main@it<k>``, the newest ``max_snapshots`` kept),
* main exploiters (``exploiter<k>``): a PPO copy of the main agent trained *only* against a frozen
  main, added to the league when its exploit phase ends (and its validation score vs. the frozen
  main is logged, so a failed exploiter is visible).

Every iteration the opponent distribution is ``self_share`` self-play plus PFSP over the members,
``f(p) = (1 - p) ** 2 + floor`` with ``p`` the main agent's decayed win rate against the member
(``ares_u.league.pfsp``). Rollouts run on the CPU worker pool (``league_rollout``); the learner is
the only process that trains (DirectML when available) with E1's clipped PPO update. Training
battles use Gen1 *training* teams only, so the test splits (incl. Gen2/Gen3 transfer) stay unseen.

Outputs (``out``): ``metrics.jsonl``, ``config.json``, ``checkpoints/it<k>.pt``, ``final.pt``,
``league.json`` (members, payoff table, exploiter log). Live status: ``artifacts/live/league``.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ares_u.battle.model import Weights, build_policy, load_numpy, to_numpy
from ares_u.battle.ppo import PPOConfig, concat, make_optimizer, ppo_update, save_checkpoint
from ares_u.battle.rollout import WorkerPool
from ares_u.battle.training import MetricsLog, Timer, device_label, linear, outcome_stats, resolve_device

from .pfsp import PayoffTable, distribution

SELF = "self"


@dataclass
class LeagueConfig:
    seed: int = 0
    total_steps: int = 3_000_000      # main-agent environment steps (exploiter steps are extra)
    steps_per_iter: int = 32_768
    concurrency: int = 32
    lr: float = 1.0e-4                # fine-tuning a trained policy: lower than E1's 2.5e-4
    lr_end_frac: float = 0.2
    ent_coef: float = 0.004
    ent_coef_end: float = 0.002
    self_share: float = 0.2
    pfsp_power: float = 2.0
    pfsp_floor: float = 0.02
    snapshot_every: int = 10          # iterations between frozen main snapshots
    max_snapshots: int = 4
    checkpoint_every: int = 8         # iterations between champion candidates
    exploiter_every: int = 24         # iterations between exploiter phases (0 disables)
    exploiter_steps: int = 196_608
    exploiter_lr: float = 2.0e-4
    gamma: float = 0.99
    lam: float = 0.95
    device: str = "dml"
    members: tuple[str, ...] = ()     # catalogue names of the starting league
    init: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    def ppo(self, lr: float) -> PPOConfig:
        """E1's PPO hyper-parameters (epochs, minibatch, clip, target KL, ...) with this run's rates."""
        return PPOConfig(lr=lr, ent_coef=self.ent_coef, ent_coef_end=self.ent_coef_end, gamma=self.gamma,
                         lam=self.lam, seed=self.seed, device=self.device, lr_warmup=10)


@dataclass
class Roster:
    """League members (name -> spec) and which worker already holds which member's controller."""
    workers: int
    specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    shipped: list[set[str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.shipped:
            self.shipped = [set() for _ in range(self.workers)]

    def add(self, name: str, spec: dict[str, Any]) -> None:
        self.specs[name] = {**spec, "name": name}
        for held in self.shipped:
            held.discard(name)  # a replaced member must be shipped again

    def remove(self, name: str) -> None:
        self.specs.pop(name, None)

    def shipment(self, worker: int, extra: Mapping[str, dict[str, Any]] | None = None
                 ) -> tuple[dict[str, dict[str, Any]], list[str]]:
        """(specs the worker lacks, names it must keep); marks them as shipped."""
        wanted = {**self.specs, **dict(extra or {})}
        held = self.shipped[worker]
        held.intersection_update(wanted)
        ship = {name: spec for name, spec in wanted.items() if name not in held}
        held.update(ship)
        return ship, list(wanted)

    @property
    def names(self) -> list[str]:
        return list(self.specs)


def snapshot_names(names: Sequence[str]) -> list[str]:
    return [name for name in names if name.startswith("main@")]


def prune_snapshots(roster: Roster, table: PayoffTable, keep: int) -> list[str]:
    """Drop the oldest main snapshots beyond ``keep``; returns the removed names."""
    snapshots = snapshot_names(roster.names)
    removed = snapshots[:max(0, len(snapshots) - keep)]
    for name in removed:
        roster.remove(name)
        table.remove(name)
    return removed


def rollout_tasks(roster: Roster, weights: Weights, opponents: Mapping[str, float], config: LeagueConfig,
                  iteration: int, steps: int, phase: str = "main",
                  extra: Mapping[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    per_worker = max(64, steps // roster.workers)
    tasks = []
    for worker in range(roster.workers):
        ship, keep = roster.shipment(worker, extra)
        tasks.append({"type": "league_rollout", "method": "ppo", "weights": weights, "seed": config.seed,
                      "phase": phase, "iteration": iteration, "steps": per_worker, "opponents": dict(opponents),
                      "ship": ship, "keep": keep, "gamma": config.gamma, "lam": config.lam,
                      "concurrency": config.concurrency, "generation": 1})
    return tasks


def member_results(results: Sequence[Mapping[str, Any]]) -> list[tuple[str, float]]:
    return [(str(item["opponent"]), float(item["outcome"])) for result in results for item in result["stats"]
            if item["opponent"] != SELF]


def train_league(config: LeagueConfig, out: Path, pool: WorkerPool, init_weights: Weights,
                 members: Mapping[str, dict[str, Any]],
                 exploiter_check: Callable[[Weights, Weights], float] | None = None,
                 publish: Callable[[dict[str, Any]], None] | None = None) -> Path:
    """Train the main agent; returns ``out / "final.pt"``.

    ``members``: starting league (name -> spec). ``exploiter_check(exploiter, frozen_main)`` returns the
    exploiter's validation score against the frozen main (logged; never used to train).
    """
    import torch

    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    device = resolve_device(config.device)
    model = build_policy("ppo")
    load_numpy(model, init_weights)
    model = model.to(device)
    model.eval()
    optimizer = make_optimizer(model, config.lr)
    ppo_config = config.ppo(config.lr)
    rng = np.random.default_rng(config.seed)
    log = MetricsLog(out / "metrics.jsonl")
    if log.path.exists():
        log.path.unlink()
    (out / "config.json").write_text(json.dumps({**config.to_json(), "device_used": device_label(device)},
                                                indent=2), encoding="utf-8")
    roster = Roster(pool.size)
    table = PayoffTable()
    for name, spec in members.items():
        roster.add(name, spec)
        table.add(name)
    exploiters: list[dict[str, Any]] = []
    events: list[str] = []
    timer = Timer()
    steps = iteration = 0
    last_stats: dict[str, float] = {}

    def event(text: str) -> None:
        events.append(f"{time.strftime('%H:%M:%S')} {text}")
        del events[:-20]

    def status(goal: str) -> None:
        if publish is None:
            return
        rates = table.rates(roster.names)
        weights = distribution(table, roster.names, config.self_share, config.pfsp_power, config.pfsp_floor)
        publish({"kind": "league", "game": "stadium", "generation": 1,
                 "agent": "league main (PPO entity Transformer from E1 seed 4, PFSP f(p)=(1-p)^2)",
                 "frames": steps, "fps": round(steps / max(1e-9, timer.elapsed()), 1), "goal": goal,
                 "stats": {"iteration": iteration, "steps": steps, "total_steps": config.total_steps,
                           "members": len(roster.names), "exploiters": len(exploiters),
                           "win_rate": {name: round(rate, 3) for name, rate in rates.items()},
                           "train_win_self": round(last_stats.get("train_win_self", 0.5), 3),
                           "mean_turns": round(last_stats.get("mean_turns", 0.0), 2)},
                 "knowledge": {"pfsp": {name: round(weight, 3) for name, weight in weights.items()}},
                 "events": list(events)})

    def run_exploiter(at_iteration: int) -> None:
        index = len(exploiters)
        frozen = to_numpy(model)
        target = f"main@x{index}"
        exploiter = build_policy("ppo")
        load_numpy(exploiter, frozen)
        exploiter = exploiter.to(device)
        exploiter.eval()
        x_optimizer = make_optimizer(exploiter, config.exploiter_lr)
        x_config = config.ppo(config.exploiter_lr)
        frozen_spec = {"method": "ppo", "weights": frozen, "greedy": True, "name": target}
        event(f"exploiter{index}: training against {target}")
        status(f"exploiter{index} hunting the frozen main agent")
        done, x_iteration, wins = 0, 0, []
        while done < config.exploiter_steps:
            results = pool.broadcast(rollout_tasks(roster, to_numpy(exploiter), {target: 1.0}, config, x_iteration,
                                                   config.steps_per_iter, f"exploiter{index}", {target: frozen_spec}))
            data = concat(results)
            done += int(data["act"].shape[0])
            losses = ppo_update(exploiter, x_optimizer, data, x_config, device, rng, config.ent_coef,
                                config.exploiter_lr)
            stats = outcome_stats([s for r in results for s in r["stats"]])
            wins.append(stats.get(f"train_win_{target}", 0.5))
            log.write({"kind": "exploiter", "index": index, "iteration": x_iteration, "steps": done,
                       "main_steps": steps, **losses, **stats})
            x_iteration += 1
        weights = to_numpy(exploiter)
        check = exploiter_check(weights, frozen) if exploiter_check is not None else float("nan")
        name = f"exploiter{index}"
        roster.add(name, {"method": "ppo", "weights": weights, "greedy": True})
        table.add(name, prior=0.5)
        save_checkpoint(out / "exploiters" / f"{name}.pt", exploiter, "ppo", done,
                        {"target_iteration": at_iteration, "validation_vs_frozen_main": check})
        exploiters.append({"name": name, "at_iteration": at_iteration, "main_steps": steps, "steps": done,
                           "train_win_last": wins[-1] if wins else None, "validation_vs_frozen_main": check})
        event(f"{name} joins the league (val score vs frozen main {check:.3f})")
        del exploiter, x_optimizer

    status("league training starting")
    pool.submit(rollout_tasks(roster, to_numpy(model), distribution(table, roster.names, config.self_share,
                                                                     config.pfsp_power, config.pfsp_floor),
                              config, 0, config.steps_per_iter))
    while pool.pending:
        results = pool.collect()
        data = concat(results)
        batch = int(data["act"].shape[0])
        progress = steps / max(1, config.total_steps)
        steps += batch
        table.update(member_results(results))
        done = steps >= config.total_steps
        exploit_now = (config.exploiter_every > 0 and (iteration + 1) % config.exploiter_every == 0 and not done)
        opponents = distribution(table, roster.names, config.self_share, config.pfsp_power, config.pfsp_floor)
        if not done and not exploit_now:  # pipelined: next batch plays the pre-update policy (stored logp)
            pool.submit(rollout_tasks(roster, to_numpy(model), opponents, config, iteration + 1,
                                      config.steps_per_iter))
        lr = linear(config.lr, config.lr * config.lr_end_frac, progress)
        ent = linear(config.ent_coef, config.ent_coef_end, progress)
        losses = ppo_update(model, optimizer, data, ppo_config, device, rng, ent, lr)
        last_stats = outcome_stats([s for r in results for s in r["stats"]])
        log.write({"kind": "train", "iteration": iteration, "steps": steps, "wall": round(timer.elapsed(), 2),
                   "batch": batch, "lr": lr, "ent_coef": ent, **losses, **last_stats,
                   "pfsp": {name: round(weight, 4) for name, weight in opponents.items()},
                   "win_rate": {name: round(rate, 4) for name, rate in table.rates(roster.names).items()}})
        if (iteration + 1) % config.checkpoint_every == 0 or done:
            save_checkpoint(out / "checkpoints" / f"it{iteration + 1:04d}.pt", model, "ppo", steps,
                            {"iteration": iteration + 1})
        if (iteration + 1) % config.snapshot_every == 0 and not done:
            name = f"main@it{iteration + 1}"
            roster.add(name, {"method": "ppo", "weights": to_numpy(model), "greedy": True})
            table.add(name)
            for removed in prune_snapshots(roster, table, config.max_snapshots):
                event(f"{removed} retired")
            event(f"{name} frozen into the league")
        if exploit_now:
            run_exploiter(iteration + 1)
            pool.submit(rollout_tasks(roster, to_numpy(model),
                                      distribution(table, roster.names, config.self_share, config.pfsp_power,
                                                   config.pfsp_floor), config, iteration + 1,
                                      config.steps_per_iter))
        hardest = min(table.rates(roster.names).items(), key=lambda item: item[1], default=("-", 0.5))
        status(f"main agent: {steps:,}/{config.total_steps:,} steps; hardest member {hardest[0]} "
               f"(win {hardest[1]:.2f})")
        iteration += 1
    final = out / "final.pt"
    save_checkpoint(final, model, "ppo", steps, {"iterations": iteration, "wall": timer.elapsed(),
                                                 "device": device_label(device), "init": config.init})
    league_state = {"members": {name: {key: value for key, value in spec.items() if key != "weights"}
                                for name, spec in roster.specs.items()},
                    "payoff": table.state(), "win_rate": table.rates(roster.names), "exploiters": exploiters,
                    "steps": steps, "iterations": iteration, "wall": timer.elapsed()}
    (out / "league.json").write_text(json.dumps(league_state, indent=2, default=float), encoding="utf-8")
    event("training finished")
    status("training finished; champion selection next")
    return final
