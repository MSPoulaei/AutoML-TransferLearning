"""Quick-Tune (Pineda Arango et al., ICLR 2024) as a replay baseline, through the official QTT package.

QTT's ``QuickOptimizer`` is cost-aware, gray-box Bayesian optimisation
(DyHPO-style). Its deep-kernel GP performance predictor and its cost
predictor are meta-trained on learning curves from *other* datasets. Each
``ask`` proposes (config, next epoch); we train that epoch in the replay
environment and ``tell`` the score back.

Protocol choices (state them in the paper):

* **Meta-training** is leave-one-dataset-out within the split. Predictors are
  meta-trained once per held-out dataset (seed 0), cached on disk, and reused
  across optimisation seeds. Seeds change the optimiser's randomness, not the
  meta-training.
* **Meta-features**: ``num_classes`` only, the same information
  :class:`MetaPrior` gets.
* **QTT defaults** otherwise: EI acquisition, ``cost_aware=True``, 3 random
  initial steps, no online refitting (QTT's default; refitting is available via
  ``refit=True``).

Install: ``pip install --no-deps quicktunetool gpytorch ConfigSpace pandas``.
QTT pins ``scikit-learn==1.5`` and ``numpy<2`` and lists a ``fimm`` package
that its code never imports. We do not install those. ``_qtt_compat`` makes
it run on current scikit-learn.
"""

from __future__ import annotations

import copy
import os
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np

from ..quicktune_data import HP_KEYS, MAX_EPOCHS, ReplayTask
from ..replay_env import ReplayEnv
from .base import SearchMethod

DEFAULT_CACHE = Path(os.environ.get("QUICKTUNE_CACHE", "results/cache/quicktune"))


def default_cache() -> Path:
    """Read at call time, so ``run.py --quicktune-cache`` can redirect it before workers start."""
    return Path(os.environ.get("QUICKTUNE_CACHE", "results/cache/quicktune"))


def _to_local_device(predictor):
    """QTT stores the training device in the predictor and moves the model there on use.
    A cache built on a GPU would then fail on a CPU machine; point it at what is available here."""
    import torch

    if hasattr(predictor, "device"):
        predictor.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return predictor


def _frame(rows: list[dict]):
    """DataFrame with native dtypes as QTT expects: float (NaN for None), bool, or str."""
    import pandas as pd

    df = pd.DataFrame(rows)
    for col in df.columns:
        vals = [v for v in df[col] if v is not None and not (isinstance(v, float) and np.isnan(v))]
        if vals and all(isinstance(v, bool) for v in vals):
            df[col] = df[col].map(lambda v: bool(v) if v is not None else False).astype(bool)
        elif vals and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        else:
            df[col] = df[col].map(str)
    return df


def _row(hps: dict, num_classes: int) -> dict:
    r = {k: hps.get(k) for k in HP_KEYS}
    r["num_classes"] = num_classes
    return r


def meta_train(meta_tasks: Sequence[ReplayTask], seed: int = 0, workdir: str | None = None):
    """Fit QTT's performance and cost predictors on the meta-tasks' curves."""
    from . import _qtt_compat

    _qtt_compat.apply()
    from qtt import CostPredictor, PerfPredictor

    rows, curves, costs = [], [], []
    for t in meta_tasks:
        for c in t.configs:
            rows.append(_row(c.hps, t.num_classes))
            curve = np.full(MAX_EPOCHS, np.nan)
            curve[: len(c.curve)] = c.curve
            curves.append(curve)
            costs.append(float(np.mean(c.epoch_cost)))
    X = _frame(rows)
    workdir = workdir or tempfile.mkdtemp(prefix="qtt_")
    perf = PerfPredictor(seed=seed, verbosity=0, path=workdir).fit(X, np.asarray(curves))
    cost = CostPredictor(seed=seed, verbosity=0, path=workdir).fit(X, np.asarray(costs)[:, None])
    return perf, cost


def cached_predictors(target: ReplayTask, meta_tasks: Sequence[ReplayTask], cache_dir: Path | None = None):
    """Load or meta-train (and cache) the predictors for ``target`` held out."""
    import torch

    path = cache_path(target, cache_dir or default_cache())
    if path.exists():
        # map_location: predictors meta-trained on a GPU (e.g. Kaggle) load on CPU machines.
        # weights_only=False is required for whole predictor objects; only load caches you built.
        perf, cost = torch.load(path, map_location="cpu", weights_only=False)
        return _to_local_device(perf), _to_local_device(cost)
    path.parent.mkdir(parents=True, exist_ok=True)
    # One scratch dir per target: parallel cache builders must not share QTT's checkpoint files.
    predictors = meta_train(meta_tasks, seed=0, workdir=str(path.parent / "qtt_work" / path.stem))
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    torch.save(predictors, tmp)
    os.replace(tmp, path)  # atomic: concurrent workers never read a half-written file
    return predictors


def cache_path(target: ReplayTask, cache_dir: Path | None = None) -> Path:
    return Path(cache_dir or default_cache()) / target.split / f"{target.name.replace('/', '__')}.pt"


class QuickTune(SearchMethod):
    name = "quicktune"
    uses_meta_data = True

    def __init__(self, cost_aware: bool = True, refit: bool = False, init_random_search_steps: int = 3, cache_dir: Path | None = None):
        self.cost_aware = cost_aware
        self.refit = refit
        self.init_random_search_steps = init_random_search_steps
        self.cache_dir = cache_dir

    def run(self, env: ReplayEnv, rng: np.random.Generator, meta_tasks: Sequence[ReplayTask]) -> None:
        from . import _qtt_compat

        _qtt_compat.apply()
        from ConfigSpace import ConfigurationSpace
        from qtt import QuickOptimizer

        perf, cost = cached_predictors(env.task, meta_tasks, self.cache_dir)
        seed = int(rng.integers(2**31))
        opt = QuickOptimizer(
            ConfigurationSpace(),  # unused: the candidate pool is given explicitly below
            env.max_epochs,
            perf_predictor=copy.deepcopy(perf),
            cost_predictor=copy.deepcopy(cost) if self.cost_aware else None,
            cost_aware=self.cost_aware,
            refit=self.refit,
            init_random_search_steps=self.init_random_search_steps,
            seed=seed,
            verbosity=0,
            path=tempfile.mkdtemp(prefix="qtt_run_"),
        )
        ids = env.config_ids
        # QTT draws its random initial configs with set.pop(), which is not seeded.
        # Shuffling the pool order with our rng makes those draws seed-dependent.
        ids = [ids[i] for i in rng.permutation(len(ids))]
        pool = _frame([_row(env.hps(c), env.task.num_classes) for c in ids])
        opt.setup_pandas(pool.drop(columns=["num_classes"]), metafeat={"num_classes": env.task.num_classes})

        while True:
            opt.ante()
            trial = opt.ask()
            if trial is None:
                return
            cid = ids[trial["config-id"]]
            fidelity = int(trial["fidelity"])
            score = env.train(cid, fidelity)
            # A curve that ended early (divergence, time limit) is finished: report its
            # last value at the requested fidelity and QTT will not ask for it again.
            if env.is_finished(cid) and fidelity < env.max_epochs:
                opt.stoped.add(trial["config-id"])
            opt.tell({"config-id": trial["config-id"], "fidelity": fidelity, "score": score, "status": True})


class QuickTuneNoCost(QuickTune):
    """Ablation: Quick-Tune with the cost predictor switched off (plain EI over the performance predictor).
    Checks whether cost-aware search, which prefers cheap configurations, explains Quick-Tune's
    results at short budgets."""

    name = "quicktune_nocost"

    def __init__(self, **kwargs):
        super().__init__(cost_aware=False, **kwargs)
