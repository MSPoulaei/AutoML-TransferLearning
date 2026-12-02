"""A budgeted, multi-fidelity replay environment over recorded learning curves.

A method sees the pool of configurations (hyper-parameters only, never the
curves) and may call :meth:`ReplayEnv.train` to train a configuration up to
some epoch. Semantics:

* **Freeze-thaw**: continuing a configuration from epoch ``k`` to ``m`` costs
  only epochs ``k+1..m``, as when a paused run is resumed.
* **Cost** is the recorded wall-clock time (train + eval) of those epochs.
  When the budget runs out mid-request, the epochs that fit are recorded and
  :class:`BudgetExhausted` is raised.
* A curve that ends before ``max_epochs`` (early stop, divergence, time
  limit) means the configuration cannot be trained further. Asking for more
  returns its last value for free.
* Every observed epoch updates the **incumbent** (best validation value seen
  so far). The anytime trajectory (elapsed seconds, incumbent) is what the
  protocol scores.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

from .quicktune_data import MAX_EPOCHS, ConfigRecord, ReplayTask


class BudgetExhausted(Exception):
    """The wall-clock budget is spent; the run is over."""


@dataclass(frozen=True)
class Observation:
    config_id: str
    epoch: int
    value: float
    elapsed: float  # seconds spent when this value became known


class ReplayEnv:
    def __init__(self, task: ReplayTask, budget_seconds: float, max_epochs: int = MAX_EPOCHS):
        self.task = task
        self.budget = float(budget_seconds)
        self.max_epochs = max_epochs
        self.elapsed = 0.0
        self.incumbent = -math.inf
        self.incumbent_config: Optional[str] = None
        self.observations: list[Observation] = []
        self.trajectory: list[tuple[float, float]] = []  # (elapsed, incumbent) at each improvement
        self._records = task.by_id()
        self._progress: dict[str, int] = {}

    # ----------------------------------------------------------- what methods see

    @property
    def config_ids(self) -> list[str]:
        return [c.config_id for c in self.task.configs]

    def hps(self, config_id: str) -> dict[str, Any]:
        return dict(self._records[config_id].hps)

    def epochs_done(self, config_id: str) -> int:
        return self._progress.get(config_id, 0)

    def is_finished(self, config_id: str) -> bool:
        """True once a config is trained to its last available epoch."""
        rec = self._records[config_id]
        return self.epochs_done(config_id) >= min(rec.n_epochs, self.max_epochs)

    def observed_curve(self, config_id: str) -> list[float]:
        rec = self._records[config_id]
        return list(rec.curve[: self.epochs_done(config_id)])

    @property
    def remaining(self) -> float:
        return max(0.0, self.budget - self.elapsed)

    # ------------------------------------------------------------------ actions

    def train(self, config_id: str, epoch: int) -> float:
        """Train ``config_id`` up to ``epoch`` (1-based) and return its validation value there.

        Raises :class:`BudgetExhausted` if the budget runs out on the way; the
        epochs that fitted are still recorded.
        """
        rec: ConfigRecord = self._records[config_id]
        target = max(1, min(epoch, rec.n_epochs, self.max_epochs))
        done = self.epochs_done(config_id)
        for e in range(done + 1, target + 1):
            cost = rec.epoch_cost[e - 1]
            if self.elapsed + cost > self.budget:
                self.elapsed = self.budget
                raise BudgetExhausted()
            self.elapsed += cost
            self._progress[config_id] = e
            self._record(Observation(config_id, e, rec.curve[e - 1], self.elapsed))
        return rec.curve[target - 1]

    def _record(self, obs: Observation) -> None:
        self.observations.append(obs)
        if obs.value > self.incumbent:
            self.incumbent = obs.value
            self.incumbent_config = obs.config_id
            self.trajectory.append((obs.elapsed, obs.value))

    # ------------------------------------------------------------------ scoring

    def normalized_regret(self, value: Optional[float] = None) -> float:
        """(best - value) / (best - worst) over the pool's best-epoch values, clipped to [0, 1]."""
        v = self.incumbent if value is None else value
        if not math.isfinite(v):
            return 1.0
        best, worst = self.task.best_value, self.task.worst_value
        if best <= worst:
            return 0.0
        return float(min(1.0, max(0.0, (best - v) / (best - worst))))
