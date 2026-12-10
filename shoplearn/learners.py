"""My three Lab 07 functions: value iteration's backup, epsilon-greedy choice, Q-learning update."""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray,
                   v: np.ndarray, gamma: float) -> np.ndarray:
    """One-step lookahead q[s, a] = R[s, a] + gamma * sum_s' P[s, a, s'] v[s'].

    Illegal orders get -inf so they never win a max.
    """
    q = reward + gamma * (p_next @ v)
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability epsilon a random legal order, otherwise the best one (ties: smaller order)."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    row = np.where(mask[state], q[state], -np.inf)
    return int(np.argmax(row))


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """Move Q(state, action) a step alpha towards reward + gamma * max_a' Q(next_state, a')."""
    best_next = np.max(np.where(mask[next_state], q[next_state], -np.inf))
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
