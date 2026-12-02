"""The interface every search method implements, plus shared helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from ..quicktune_data import ReplayTask
from ..replay_env import ReplayEnv


class SearchMethod(ABC):
    """A method spends ``env``'s budget by calling ``env.train(config_id, epoch)``.

    ``meta_tasks`` are *other* datasets with full curves, available to
    meta-learning methods (leave-one-dataset-out). The target task's curves are
    never visible. ``run`` ends when the method returns or ``env`` raises
    ``BudgetExhausted``.
    """

    name: str = "method"
    uses_meta_data: bool = False

    @abstractmethod
    def run(self, env: ReplayEnv, rng: np.random.Generator, meta_tasks: Sequence[ReplayTask]) -> None:
        ...


def train_to_end(env: ReplayEnv, config_id: str) -> float:
    """Full-fidelity evaluation: train a config to the maximum number of epochs."""
    return env.train(config_id, env.max_epochs)


def best_value_so_far(env: ReplayEnv, config_id: str) -> float:
    curve = env.observed_curve(config_id)
    return max(curve) if curve else float("-inf")
