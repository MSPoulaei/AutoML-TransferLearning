"""TPE (Bergstra et al., 2011) and BOHB (Falkner et al., 2018) on a finite configuration pool.

The replay benchmark can only evaluate the logged configurations, so both
methods pick from the untried pool rather than sampling a continuous space:

* The acquisition l(x)/g(x) is maximised *exactly* over the pool, instead of
  over samples drawn from l. On a pool of at most a few hundred configs this
  is cheap, and it is at least as strong as sampling.
* Densities are per-hyperparameter Parzen estimators. A numeric HP (log-scaled
  where it spans decades) gets Gaussian kernels, with Scott's bandwidth and
  a wide prior component. A categorical one (anything with strings, bools or
  None: conditional HPs included) gets smoothed frequencies.
* We use BOHB instead of DEHB. Differential evolution needs a vector space
  and mutation; on a pool of conditional, mostly categorical configs it would
  reduce to nearest-neighbour projection. BOHB is the model-based
  multi-fidelity baseline that fits the pool directly.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..features import LOG_KEYS, _is_number
from ..quicktune_data import ReplayTask
from ..replay_env import ReplayEnv
from .base import SearchMethod, train_to_end
from .simple import Hyperband


class PoolParzen:
    """Product of per-HP Parzen densities, fitted to a few observed configs, scored on pool configs."""

    def __init__(self, pool: Sequence[dict[str, Any]]):
        keys = sorted({k for h in pool for k in h})
        self.numeric = [k for k in keys if all(_is_number(h.get(k)) for h in pool)]
        self.categorical = {k: sorted({str(h.get(k)) for h in pool}) for k in keys if k not in self.numeric}
        self._pool_num = {k: np.array([self._x(k, h[k]) for h in pool]) for k in self.numeric}

    @staticmethod
    def _x(k: str, v: float) -> float:
        return math.log10(v + 1e-8) if k in LOG_KEYS else float(v)

    def logpdf(self, observed: Sequence[dict[str, Any]], candidates: Sequence[dict[str, Any]]) -> np.ndarray:
        n = len(observed)
        out = np.zeros(len(candidates))
        for k in self.numeric:
            pool = self._pool_num[k]
            lo, hi = pool.min(), pool.max()
            span = max(hi - lo, 1e-6)
            obs = np.array([self._x(k, h[k]) for h in observed])
            cand = np.array([self._x(k, h[k]) for h in candidates])
            # Scott's rule, clipped so a few identical points still give a usable density.
            bw = np.clip(1.06 * (obs.std() if n > 1 else span) * max(n, 1) ** (-0.2), 0.03 * span, span)
            centres = np.append(obs, (lo + hi) / 2)
            widths = np.append(np.full(n, bw), span)  # the prior: one wide kernel over the pool's range
            z = (cand[:, None] - centres[None, :]) / widths[None, :]
            dens = (np.exp(-0.5 * z**2) / widths[None, :]).sum(1) / (n + 1)
            out += np.log(dens + 1e-300)
        for k, cats in self.categorical.items():
            counts = {c: 1.0 for c in cats}  # Laplace prior
            for h in observed:
                counts[str(h.get(k))] += 1.0
            total = sum(counts.values())
            out += np.log([counts.get(str(h.get(k)), 1.0) / total for h in candidates])
        return out


def tpe_pick(pool: PoolParzen, scored: dict[str, float], candidates: list[str], hps, gamma: float, rng) -> str:
    """The candidate maximising log l(x) - log g(x), where l fits the top ``gamma`` share of ``scored``."""
    ranked = sorted(scored, key=scored.get, reverse=True)
    n_good = min(max(1, math.ceil(gamma * len(ranked))), 25)
    good, bad = ranked[:n_good], ranked[n_good:]
    cand_hps = [hps(c) for c in candidates]
    acq = pool.logpdf([hps(c) for c in good], cand_hps) - pool.logpdf([hps(c) for c in bad], cand_hps)
    acq = acq + 1e-9 * rng.random(len(candidates))  # seed-dependent tie-breaking
    return candidates[int(np.argmax(acq))]


class TPE(SearchMethod):
    """Full-fidelity TPE: ``n_init`` random configs, then one TPE pick at a time."""

    name = "tpe"

    def __init__(self, n_init: int = 5, gamma: float = 0.15):
        self.n_init = n_init
        self.gamma = gamma

    def run(self, env: ReplayEnv, rng: np.random.Generator, meta_tasks: Sequence[ReplayTask]) -> None:
        ids = list(env.config_ids)
        pool = PoolParzen([env.hps(c) for c in ids])
        scored: dict[str, float] = {}
        for cid in rng.permutation(ids)[: self.n_init]:
            train_to_end(env, cid)
            scored[cid] = max(env.observed_curve(cid))
        while len(scored) < len(ids):
            cand = [c for c in ids if c not in scored]
            nxt = tpe_pick(pool, scored, cand, env.hps, self.gamma, rng)
            train_to_end(env, nxt)
            scored[nxt] = max(env.observed_curve(nxt))


class BOHB(Hyperband):
    """Hyperband whose new configs come from TPE (Falkner et al., 2018).

    The model is fitted at the largest fidelity with at least ``min_points``
    observations. Fidelities are the epochs at which Hyperband evaluates. A
    share ``random_fraction`` of the proposals stays random, as in BOHB.
    """

    name = "bohb"

    def __init__(self, eta: int = 3, min_epochs: int = 1, gamma: float = 0.15, random_fraction: float = 1 / 3, min_points: int = 6):
        super().__init__(eta=eta, min_epochs=min_epochs)
        self.gamma = gamma
        self.random_fraction = random_fraction
        self.min_points = min_points
        self._pool: PoolParzen | None = None

    def _scores_at_best_fidelity(self, env: ReplayEnv) -> dict[str, float]:
        curves = {c: env.observed_curve(c) for c in env.config_ids}
        for b in sorted({len(v) for v in curves.values() if v}, reverse=True):
            scored = {c: v[b - 1] for c, v in curves.items() if len(v) >= b}
            if len(scored) >= self.min_points:
                return scored
        return {}

    def new_configs(self, env: ReplayEnv, rng: np.random.Generator, n: int, queue: list[str], order: list[str]) -> list[str]:
        if self._pool is None:
            self._pool = PoolParzen([env.hps(c) for c in env.config_ids])
        started = {c for c in env.config_ids if env.epochs_done(c) > 0}
        fresh = [c for c in env.config_ids if c not in started]
        scored = self._scores_at_best_fidelity(env)
        chosen: list[str] = []
        for _ in range(n):
            avail = [c for c in fresh if c not in chosen]
            if not avail:  # every config started: refill from the default order (they continue)
                chosen.extend(super().new_configs(env, rng, n - len(chosen), queue, order))
                break
            if not scored or rng.random() < self.random_fraction:
                chosen.append(avail[int(rng.integers(len(avail)))])
            else:
                chosen.append(tpe_pick(self._pool, scored, avail, env.hps, self.gamma, rng))
        return chosen

    def run(self, env: ReplayEnv, rng: np.random.Generator, meta_tasks: Sequence[ReplayTask]) -> None:
        self._pool = None
        super().run(env, rng, meta_tasks)
