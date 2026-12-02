"""Budget-matched evaluation protocol.

Every method gets the same wall-clock budget on the same task. We score the
anytime incumbent as normalized regret on a shared time grid, and aggregate
it as mean regret and mean rank across tasks. Lower is better for both.
Regret is 1 until the first observation.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

import numpy as np

from .baselines import SearchMethod
from .quicktune_data import ReplayTask
from .replay_env import BudgetExhausted, ReplayEnv


@dataclass
class RunResult:
    method: str
    task: str
    split: str
    seed: int
    budget: float
    trajectory: list[tuple[float, float]]  # (elapsed seconds, incumbent value)
    best_value: float  # best value in the pool (regret reference)
    worst_value: float
    final_incumbent: float
    final_regret: float
    n_configs_touched: int
    n_epochs_observed: int
    method_seconds: float  # the method's own compute (surrogates, LLM calls); not charged to the budget
    extra: dict = field(default_factory=dict)  # e.g. LLM tokens and dollars

    def to_dict(self) -> dict:
        return asdict(self)


def run_one(
    method: SearchMethod,
    task: ReplayTask,
    budget: float,
    seed: int,
    meta_tasks: Sequence[ReplayTask] = (),
) -> RunResult:
    env = ReplayEnv(task, budget)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    try:
        method.run(env, rng, meta_tasks if method.uses_meta_data else ())
    except BudgetExhausted:
        pass
    return RunResult(
        method=method.name,
        task=task.name,
        split=task.split,
        seed=seed,
        budget=budget,
        trajectory=list(env.trajectory),
        best_value=task.best_value,
        worst_value=task.worst_value,
        final_incumbent=env.incumbent,
        final_regret=env.normalized_regret(),
        n_configs_touched=len({o.config_id for o in env.observations}),
        n_epochs_observed=len(env.observations),
        method_seconds=time.perf_counter() - t0,
        extra=dict(getattr(method, "run_info", {}) or {}),
    )


def regret_curve(result: RunResult, grid: np.ndarray) -> np.ndarray:
    """Normalized regret of the incumbent at each time in ``grid`` (step function)."""
    span = result.best_value - result.worst_value
    out = np.ones(len(grid))
    if not result.trajectory or span <= 0:
        return out if span > 0 else np.zeros(len(grid))
    times = np.array([t for t, _ in result.trajectory])
    values = np.array([v for _, v in result.trajectory])
    idx = np.searchsorted(times, grid, side="right") - 1
    has = idx >= 0
    out[has] = np.clip((result.best_value - values[idx[has]]) / span, 0.0, 1.0)
    return out


def time_grid(budget: float, n: int = 50, log: bool = True) -> np.ndarray:
    """Evaluation times. Log spacing (from 1% of the budget) emphasises anytime behaviour."""
    if log:
        return np.geomspace(budget / 100, budget, n)
    return np.linspace(budget / n, budget, n)


def aggregate(results: Sequence[RunResult], grid: Optional[np.ndarray] = None) -> dict:
    """Mean regret and mean rank per method over the grid, plus final-budget summaries.

    Ranks are computed per (task, seed) across methods and then averaged.
    Every method must have run the same (task, seed) pairs.
    """
    if not results:
        return {}
    budget = results[0].budget
    grid = time_grid(budget) if grid is None else grid
    methods = sorted({r.method for r in results})
    keys = sorted({(r.task, r.seed) for r in results})
    by = {(r.method, r.task, r.seed): r for r in results}
    missing = [(m, k) for m in methods for k in keys if (m, *k) not in by]
    if missing:
        raise ValueError(f"Unbalanced results, e.g. missing {missing[:3]}")

    R = np.stack([np.stack([regret_curve(by[(m, *k)], grid) for k in keys]) for m in methods])  # (M, K, T)
    # Average ranks with ties shared; rank 1 = lowest regret.
    ranks = np.empty_like(R)
    for k in range(R.shape[1]):
        for t in range(R.shape[2]):
            col = R[:, k, t]
            order = col.argsort(kind="stable")
            r = np.empty(len(col))
            r[order] = np.arange(1, len(col) + 1)
            for v in np.unique(col):  # tie correction
                mask = col == v
                r[mask] = r[mask].mean()
            ranks[:, k, t] = r

    summary = {}
    for i, m in enumerate(methods):
        summary[m] = {
            "mean_regret_curve": R[i].mean(0).tolist(),
            "mean_rank_curve": ranks[i].mean(0).tolist(),
            "final_regret_mean": float(R[i, :, -1].mean()),
            "final_regret_sem": float(R[i, :, -1].std(ddof=1) / np.sqrt(R.shape[1])) if R.shape[1] > 1 else 0.0,
            "final_rank_mean": float(ranks[i, :, -1].mean()),
            "anytime_regret_auc": float(R[i].mean()),
            "anytime_rank_auc": float(ranks[i].mean()),
        }
    return {"grid": grid.tolist(), "n_runs_per_method": len(keys), "methods": summary}
