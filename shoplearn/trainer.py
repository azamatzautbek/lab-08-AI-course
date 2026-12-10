"""Q-learning that can stop and continue: the loop of run_q_learning, split into sessions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask

from .learners import epsilon_greedy, q_update

GAMMA = 0.95


@dataclass
class TrainingState:
    """Everything needed to continue training as if the program had never stopped."""

    fee: int
    seed: int
    alpha: float
    half_life: float
    epsilon: float
    days: int
    q: np.ndarray
    visits: np.ndarray
    state: int
    env_state: dict[str, Any]
    agent_rng: dict[str, Any]

    @property
    def params(self) -> ShopParams:
        return ShopParams(order_fixed_cost=self.fee)


def new_state(fee: int, seed: int, alpha: float, half_life: float, epsilon: float) -> TrainingState:
    """Day 0: the same seeding as run_q_learning."""
    params = ShopParams(order_fixed_cost=fee)
    env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    state, _ = env.reset(seed=env_seed)
    return TrainingState(fee, seed, alpha, half_life, epsilon, 0, q, np.zeros(mask.shape),
                         state, env.get_state(), agent_rng.bit_generator.state)


def train(ts: TrainingState, n_days: int) -> TrainingState:
    """Continue ts for n_days more days (in place, also returned). Same loop as run_q_learning."""
    params = ts.params
    mask = legal_mask(params)
    env = InventoryEnv(params)
    env.set_state(ts.env_state)
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = ts.agent_rng
    q, visits, state = ts.q, ts.visits, ts.state
    for _ in range(n_days):
        action = int(epsilon_greedy(q, state, ts.epsilon, mask, agent_rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = ts.alpha / (1.0 + visits[state, action] / ts.half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()
    ts.state, ts.days = state, ts.days + n_days
    ts.env_state, ts.agent_rng = env.get_state(), agent_rng.bit_generator.state
    return ts
