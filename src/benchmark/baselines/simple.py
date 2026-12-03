"""Model-free baselines: random search and Hyperband (freeze-thaw continuation)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ..quicktune_data import ReplayTask
from ..replay_env import ReplayEnv
from .base import SearchMethod, best_value_so_far, train_to_end


class RandomSearch(SearchMethod):
    """Train uniformly random configurations, each to full fidelity."""

    name = "random"

    def run(self, env: ReplayEnv, rng: np.random.Generator, meta_tasks: Sequence[ReplayTask]) -> None:
        for cid in rng.permutation(env.config_ids):
            train_to_end(env, cid)


class Hyperband(SearchMethod):
    """Hyperband (Li et al., 2018) with eta=3 over epochs 1..max_epochs.

    Promoted configurations continue from where they stopped (freeze-thaw), so
    a promotion costs only the extra epochs. New configurations are drawn
    without replacement in the order given by :meth:`candidate_order`, which
    subclasses override to inject a prior.
    """

    name = "hyperband"

    def __init__(self, eta: int = 3, min_epochs: int = 1):
        self.eta = eta
        self.min_epochs = min_epochs

    def candidate_order(self, env: ReplayEnv, rng: np.random.Generator, meta_tasks: Sequence[ReplayTask]) -> list[str]:
        return list(rng.permutation(env.config_ids))

    def new_configs(self, env: ReplayEnv, rng: np.random.Generator, n: int, queue: list[str], order: list[str]) -> list[str]:
        """The ``n`` configs that start a bracket. Default: next in ``order``; subclasses may propose instead."""
        if len(queue) < n:  # pool exhausted: start again (configs continue where they stopped)
            queue.extend(order)
        configs = queue[:n]
        del queue[:n]
        return configs

    def run(self, env: ReplayEnv, rng: np.random.Generator, meta_tasks: Sequence[ReplayTask]) -> None:
        order = self.candidate_order(env, rng, meta_tasks)
        queue = list(order)
        R, eta = env.max_epochs, self.eta
        s_max = int(math.floor(math.log(R / self.min_epochs, eta) + 1e-9))
        while True:
            for s in range(s_max, -1, -1):
                n = int(math.ceil((s_max + 1) / (s + 1) * eta**s))
                configs = self.new_configs(env, rng, n, queue, order)
                for i in range(s + 1):
                    r = max(1, int(round(R * eta ** (i - s))))
                    for cid in configs:
                        env.train(cid, r)
                    keep = max(1, len(configs) // eta)
                    configs = sorted(configs, key=lambda c: best_value_so_far(env, c), reverse=True)[:keep]
            if all(env.is_finished(c) for c in env.config_ids):
                return
