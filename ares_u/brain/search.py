"""Decision-time search for the battle brain: belief-sampled, depth-limited Monte-Carlo over the Stadium engine.

``SearchBrain.choose(view)`` keeps the ``BattleBrain`` as the prior and adds look-ahead:

1. the brain plans the position as usual (E1 policy log-probabilities + strategic values, vetoes);
   its combined score ``log pi(a) + w * V(a)`` becomes a prior over the candidate actions, and
   run/catch/item decisions, positions the policy cannot read and single-candidate positions are
   returned unchanged;
2. the view is rebuilt as a Stadium position (``stadium_map``) and *determinized*: each world
   samples what the player cannot see (``BeliefSampler``): the foe's unrevealed moves (from its
   species' level-up learnset at its level, damage-weighted; revealed moves are always kept), its
   IVs (uniform 0-31), EVs (0), nature and ability, and its HP in points from the HP bar fraction;
3. every candidate action is played in every world with common random numbers (same engine seed
   per world): the foe's first reply comes from Greedy (with probability ``1 - foe_noise``) or a
   uniformly random legal action, then both sides play Greedy for up to ``depth`` turns; the leaf
   value is +1/-1 for a finished battle (plus a 0.1 x HP margin tie-break) or ``leaf_scale`` x the
   team HP-fraction margin otherwise;
4. the choice maximises ``Q(a) + prior_weight * log softmax(prior)(a)``.

Worlds are added until ``max_worlds`` or the time budget (``budget_ms``: no new world starts when
it would overrun the budget at the mean world cost; at least ``min_worlds``) runs out, so it runs in real time; with ``budget_ms=None`` the number of
worlds is fixed (reproducible evaluations). The search never reads the true hidden state: it only
sees the ``BattleView``.
"""
from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ares_u.battle.obs import OracleKnowledge
from core.stadium.dex import Dex
from core.stadium.engine import Battle, Fighter, MonSpec
from core.stadium.policies import GreedyDamagePolicy
from core.stadium.teams import gen3_stats

from .api import BattleView, BrainChoice
from .brain import UNSEEN_LOGP, BattleBrain, _Plan
from .stadium_map import PolicyInput
from .strategy import Analysis

_COPIED = ("status", "toxic_n", "confusion", "substitute", "seeded", "first_turn", "turns_active")


@dataclass
class SearchConfig:
    min_worlds: int = 4
    max_worlds: int = 16
    budget_ms: float | None = 150.0
    depth: int = 6
    prior_weight: float = 0.3
    foe_noise: float = 0.25
    leaf_scale: float = 0.8
    seed: int = 0


@dataclass
class SearchResult:
    action: int
    q: dict[int, float]
    prior: dict[int, float]
    worlds: int
    ms: float


class BeliefSampler:
    """Samples a concrete foe (``MonSpec``) consistent with what the player has seen."""

    def __init__(self, dex: Dex) -> None:
        self.dex = dex

    def learnset(self, species: int, level: int) -> list[int]:
        try:
            pool = list(self.dex.learnable(species, level))
        except (IndexError, KeyError):
            pool = []
        return [move for move in pool if 0 < move < len(self.dex.moves)]

    def sample_moves(self, species: int, level: int, revealed: Sequence[int], rng: random.Random) -> tuple[int, ...]:
        chosen = list(dict.fromkeys(int(move) for move in revealed))[:4]
        pool = [move for move in self.learnset(species, level) if move not in chosen]
        if len(chosen) < 4 and pool:
            if rng.random() < 0.5:  # the in-game default moveset: the last four level-up moves
                for move in reversed(pool):
                    if len(chosen) >= 4:
                        break
                    chosen.append(move)
            else:
                candidates = list(pool)
                while candidates and len(chosen) < 4:
                    weights = [float(max(10, self.dex.moves[move].power)) if self.dex.moves[move].power > 0 else 25.0
                               for move in candidates]
                    pick = rng.choices(candidates, weights=weights, k=1)[0]
                    candidates.remove(pick)
                    chosen.append(pick)
        return tuple(chosen) or (33,)  # Tackle when nothing is known at all

    def sample(self, spec: MonSpec, revealed: Sequence[int], rng: random.Random) -> MonSpec:
        species, level = int(spec.species), int(spec.level)
        moves = self.sample_moves(species, level, revealed, rng)
        if species < len(self.dex.learnsets) and self.dex.learnsets[species]:
            ivs = tuple(rng.randrange(32) for _ in range(6))
            stats = gen3_stats(self.dex, species, level, ivs, (0,) * 6, rng.randrange(25))
        else:  # synthetic species (beyond the Gen-3 dex): keep the public estimate
            ivs, stats = (15,) * 6, spec.stats
        abilities = [ability for ability in self.dex.species[species].abilities if ability] or [spec.ability]
        return MonSpec(species, level, (max(1, stats[0]), stats[1], stats[2], stats[3], stats[4], stats[5]), moves,
                       int(rng.choice(abilities)), 0, 70, (ivs[0], ivs[1], ivs[2], ivs[3], ivs[4], ivs[5]), spec.name)


def _replace_fighter(battle: Battle, side: int, slot: int, spec: MonSpec,
                     types: tuple[int, int] | None = None) -> None:
    old = battle.sides[side].party[slot]
    new = Fighter(spec, types or old.types, battle.dex)
    fraction = old.hp / max(1, old.max_hp)
    new.hp = 0 if old.hp <= 0 else max(1, round(fraction * new.max_hp))
    new.types = types or old.types
    new.stages = list(old.stages)
    for name in _COPIED:
        setattr(new, name, getattr(old, name))
    battle.sides[side].party[slot] = new


def leaf_value(battle: Battle, side: int, leaf_scale: float = 0.8) -> float:
    margin = battle.sides[side].hp_fraction() - battle.sides[1 - side].hp_fraction()
    if battle.over:
        winner = battle.winner
        if winner is None or winner == 2:
            return 0.1 * margin
        return (1.0 if winner == side else -1.0) + 0.1 * margin
    return leaf_scale * margin


@dataclass
class DeterminizedSearch:
    """The Monte-Carlo core (works on any Stadium ``Battle`` the player side 0 sees)."""
    dex: Dex
    config: SearchConfig = field(default_factory=SearchConfig)
    _greedy: GreedyDamagePolicy = field(default_factory=GreedyDamagePolicy)

    def world(self, battle: Battle, revealed: Sequence[int], rng: random.Random,
              pool: Sequence[int] = ()) -> Battle:
        """One determinization: the active foe resampled, its unseen team mates drawn from ``pool``."""
        world = battle.clone(0)
        sampler = BeliefSampler(battle.dex)
        for slot, fighter in enumerate(world.sides[1].party):
            spec = fighter.spec
            if slot == 0 or not pool:
                _replace_fighter(world, 1, slot, sampler.sample(spec, revealed if slot == 0 else (), rng))
                continue
            species = int(rng.choice(list(pool)))
            unseen = MonSpec(species, spec.level, spec.stats, (33,), 0, 0, 70, (15,) * 6,
                             battle.dex.species[species].name)
            types = battle.dex.species[species].types
            _replace_fighter(world, 1, slot, sampler.sample(unseen, (), rng), (int(types[0]), int(types[1])))
        return world

    def rollout(self, world: Battle, action: int, seed: int) -> float:
        battle = world.clone(seed)
        rng = random.Random(seed)
        knowledge = (OracleKnowledge(dex=battle.dex), OracleKnowledge(dex=battle.dex))
        first = {0: action}
        if 1 in battle.pending:
            legal = battle.legal_actions(1)
            if legal:
                first[1] = (rng.choice(legal) if rng.random() < self.config.foe_noise
                            else int(self._greedy.act(battle, 1, knowledge[1], rng)))
        battle.submit(first)
        start = battle.turn
        while not battle.over and battle.turn - start < self.config.depth:
            battle.submit({side: int(self._greedy.act(battle, side, knowledge[side], rng)) for side in battle.pending})
        return leaf_value(battle, 0, self.config.leaf_scale)

    def search(self, battle: Battle, actions: Sequence[int], prior: dict[int, float], revealed: Sequence[int],
               rng: random.Random, pool: Sequence[int] = ()) -> SearchResult:
        started = time.perf_counter()
        totals = {action: 0.0 for action in actions}
        worlds = 0
        config = self.config
        while worlds < config.max_worlds:
            world = self.world(battle, revealed, rng, pool)
            seed = rng.randrange(2 ** 31)
            for action in actions:
                totals[action] += self.rollout(world, action, seed)
            worlds += 1
            elapsed = (time.perf_counter() - started) * 1000.0
            # stop when the next world (as long as the mean one so far) would overrun the budget
            if config.budget_ms is not None and worlds >= config.min_worlds and                     elapsed * (worlds + 1) / worlds > config.budget_ms:
                break
        q = {action: totals[action] / max(1, worlds) for action in actions}
        logprior = _log_softmax(prior)
        best = max(actions, key=lambda action: (q[action] + config.prior_weight * logprior.get(action, -10.0),
                                                prior.get(action, -1e9)))
        return SearchResult(best, q, logprior, worlds, (time.perf_counter() - started) * 1000.0)


def _log_softmax(values: dict[int, float]) -> dict[int, float]:
    if not values:
        return {}
    top = max(values.values())
    total = sum(math.exp(value - top) for value in values.values())
    return {key: value - top - math.log(total) for key, value in values.items()}


class SearchBrain:
    """``BattleBrain`` + decision-time search (see the module docstring); same ``choose`` API."""

    def __init__(self, brain: BattleBrain | None = None, config: SearchConfig | None = None) -> None:
        self.brain = brain if brain is not None else BattleBrain("brain")
        self.config = config if config is not None else SearchConfig()
        self.core = DeterminizedSearch(self.brain.mapper.base, self.config)
        self._pools: dict[int, tuple[int, ...]] = {}
        self.rng = random.Random(self.config.seed)
        self.last_result: SearchResult | None = None
        self.decision_ms: list[float] = []

    @property
    def mode(self) -> str:
        return "search"

    @property
    def last_analysis(self) -> Analysis | None:
        return self.brain.last_analysis

    def analyze(self, view: BattleView) -> Analysis:
        return self.brain.analyze(view)

    def describe(self, view: BattleView, choice: BrainChoice) -> dict[str, object]:
        return self.brain.describe(view, choice)

    def pool(self, generation: int) -> tuple[int, ...]:
        """Species the foe's unseen team mates are drawn from: the game's dex up to its generation."""
        key = max(1, min(3, int(generation)))
        if key not in self._pools:
            from ares_u.battle.teams import species_pool

            dex = self.brain.mapper.base
            self._pools[key] = tuple(species for gen in range(1, key + 1) for species in species_pool(dex, gen))
        return self._pools[key]

    def choose(self, view: BattleView) -> BrainChoice:
        return self.choose_many([view])[0]

    def choose_many(self, views: Sequence[BattleView]) -> list[BrainChoice]:
        brain = self.brain
        plans = [brain._plan(view) for view in views]
        probs: list[NDArray[np.float64] | None] = [None] * len(plans)
        need = [index for index, plan in enumerate(plans) if plan.policy_input is not None]
        if need and brain.policy is not None:
            table = brain.policy.probs([plans[index].policy_input for index in need  # type: ignore[misc]
                                        if plans[index].policy_input is not None])
            for row, index in enumerate(need):
                probs[index] = table[row]
        out = [self._choose_plan(plan, probs[index]) for index, plan in enumerate(plans)]
        if plans:
            brain.last_analysis = plans[-1].analysis
        return out

    def _choose_plan(self, plan: _Plan, probs: NDArray[np.float64] | None) -> BrainChoice:
        brain = self.brain
        base = brain._decide(plan, probs)
        policy_input = plan.policy_input
        if policy_input is None or probs is None or base.kind in ("run", "item"):
            return base
        started = time.perf_counter()
        prior = self._prior(plan, policy_input, probs)
        if len(prior) < 2:
            return base
        revealed = _revealed(policy_input)
        try:
            result = self.core.search(policy_input.battle, list(prior), prior, revealed, self.rng,
                                      self.pool(plan.view.generation))
        except (ValueError, IndexError, KeyError, ZeroDivisionError):
            return base
        self.last_result = result
        self.decision_ms.append((time.perf_counter() - started) * 1000.0)
        kind, index = policy_input.action_map[result.action]
        option = plan.analysis.option(kind, index)
        label = option.label if option is not None else f"{kind}{index}"
        scores = dict(base.scores)
        for action, value in result.q.items():
            target = policy_input.action_map.get(action)
            if target is not None:
                key_option = plan.analysis.option(*target)
                scores[f"busqueda:{key_option.label if key_option else action}"] = round(value, 4)
        same = (kind, index) == (base.kind, base.index)
        reason = (option.reason or label) if option is not None else label
        reason += (f" · búsqueda {result.worlds} mundos: Q={result.q[result.action]:+.2f}"
                   + ("" if same else " (corrige al cerebro)"))
        return BrainChoice(kind, index, reason, scores)

    def _prior(self, plan: _Plan, policy_input: PolicyInput, probs: NDArray[np.float64]) -> dict[int, float]:
        brain = self.brain
        usable = {(option.kind, option.index): option for option in plan.analysis.options
                  if option.legal and option.usable}
        if not usable:
            usable = {(option.kind, option.index): option for option in plan.analysis.options if option.legal}
        prior: dict[int, float] = {}
        for action in policy_input.legal:
            target = policy_input.action_map.get(action)
            if target is None or target not in usable:
                continue
            logp = math.log(max(1e-9, float(probs[action]))) if action < len(probs) else UNSEEN_LOGP
            prior[action] = logp + brain.strategy_weight * usable[target].value
        return prior


def _revealed(policy_input: PolicyInput) -> list[int]:
    fighter = policy_input.battle.sides[1].party[0]
    revealed = getattr(policy_input, "enemy_revealed", None)
    if revealed is not None:
        return list(revealed)
    # the mapper puts exactly the revealed enemy moves into the placeholder (Struggle when none)
    return [move for move in fighter.move_ids if move != 165]


__all__ = ["BeliefSampler", "DeterminizedSearch", "SearchBrain", "SearchConfig", "SearchResult", "leaf_value"]
