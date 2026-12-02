"""Surrogate-based baselines.

* :class:`RandomForestBO`: SMAC-style Bayesian optimisation on the pool. A
  random forest predicts final validation score; per-tree spread gives the
  uncertainty; expected improvement picks the next config. Full fidelity.
* :class:`MetaPrior`: zero-shot meta-learning. A forest trained on the *other*
  datasets (leave-one-dataset-out) ranks the target pool; configs are trained
  in that order. A learned "good defaults" baseline with no adaptation.
* :class:`MetaPriorHyperband`: the same prior used to order Hyperband's
  candidates. A classical prior + multi-fidelity hybrid without an LLM, which
  GroundedTune must beat to show what the LLM adds.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor

from ..features import HPEncoder
from ..quicktune_data import ReplayTask
from ..replay_env import ReplayEnv
from .base import SearchMethod, train_to_end
from .simple import Hyperband


def _rank_normalize(values: np.ndarray) -> np.ndarray:
    """Within-task ranks scaled to [0, 1] (1 = best), so tasks of different difficulty are comparable."""
    order = values.argsort().argsort().astype(np.float64)
    return order / max(1, len(values) - 1)


class RandomForestBO(SearchMethod):
    name = "rf_bo"

    def __init__(self, n_init: int = 5, n_trees: int = 64, xi: float = 0.0):
        self.n_init = n_init
        self.n_trees = n_trees
        self.xi = xi

    def run(self, env: ReplayEnv, rng: np.random.Generator, meta_tasks: Sequence[ReplayTask]) -> None:
        ids = env.config_ids
        enc = HPEncoder().fit(env.hps(c) for c in ids)
        X = enc.transform(env.hps(c) for c in ids)
        index = {c: i for i, c in enumerate(ids)}
        tried: dict[str, float] = {}
        for cid in rng.permutation(ids)[: self.n_init]:
            tried[cid] = max(train_to_end(env, cid), max(env.observed_curve(cid)))
        while len(tried) < len(ids):
            rf = RandomForestRegressor(
                n_estimators=self.n_trees, min_samples_leaf=2, random_state=int(rng.integers(2**31))
            )
            Xt = X[[index[c] for c in tried]]
            y = np.array(list(tried.values()))
            rf.fit(Xt, y)
            cand = [c for c in ids if c not in tried]
            Xc = X[[index[c] for c in cand]]
            per_tree = np.stack([t.predict(Xc) for t in rf.estimators_])
            mu, sd = per_tree.mean(0), per_tree.std(0) + 1e-9
            best = y.max()
            z = (mu - best - self.xi) / sd
            ei = (mu - best - self.xi) * norm.cdf(z) + sd * norm.pdf(z)
            nxt = cand[int(np.argmax(ei))]
            train_to_end(env, nxt)
            tried[nxt] = max(env.observed_curve(nxt))


class _MetaSurrogate:
    """Forest mapping (task meta-features + HPs) -> within-task rank of the config's best value."""

    def __init__(self, meta_tasks: Sequence[ReplayTask], seed: int, n_trees: int = 128):
        hps, metas, ys = [], [], []
        for t in meta_tasks:
            vals = np.array([c.best for c in t.configs])
            ranks = _rank_normalize(vals)
            for c, r in zip(t.configs, ranks):
                hps.append(c.hps)
                metas.append(self.task_features(t.num_classes))
                ys.append(r)
        self.encoder = HPEncoder().fit(hps)
        X = np.hstack([self.encoder.transform(hps), np.asarray(metas)])
        self.model = RandomForestRegressor(n_estimators=n_trees, min_samples_leaf=3, n_jobs=1, random_state=seed)
        self.model.fit(X, np.asarray(ys))

    @staticmethod
    def task_features(num_classes: int) -> list[float]:
        return [math.log(max(num_classes, 2))]

    def score(self, env: ReplayEnv) -> dict[str, float]:
        ids = env.config_ids
        X = np.hstack(
            [
                self.encoder.transform(env.hps(c) for c in ids),
                np.asarray([self.task_features(env.task.num_classes)] * len(ids)),
            ]
        )
        return dict(zip(ids, self.model.predict(X)))


class MetaPrior(SearchMethod):
    name = "meta_prior"
    uses_meta_data = True

    def run(self, env: ReplayEnv, rng: np.random.Generator, meta_tasks: Sequence[ReplayTask]) -> None:
        scores = _MetaSurrogate(meta_tasks, seed=int(rng.integers(2**31))).score(env)
        # Small random tie-breaking so seeds differ when predictions tie.
        order = sorted(scores, key=lambda c: scores[c] + 1e-6 * rng.random(), reverse=True)
        for cid in order:
            train_to_end(env, cid)


class MetaPriorHyperband(Hyperband):
    name = "meta_prior_hyperband"
    uses_meta_data = True

    def candidate_order(self, env: ReplayEnv, rng: np.random.Generator, meta_tasks: Sequence[ReplayTask]) -> list[str]:
        scores = _MetaSurrogate(meta_tasks, seed=int(rng.integers(2**31))).score(env)
        return sorted(scores, key=lambda c: scores[c] + 1e-6 * rng.random(), reverse=True)
