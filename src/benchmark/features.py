"""Numeric encoding of Quick-Tune hyper-parameter dicts for surrogate models."""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np

# Numeric hyper-parameters that span orders of magnitude.
LOG_KEYS = {"lr", "weight_decay", "warmup_lr", "sp_reg", "delta_reg", "bss_reg", "cotuning_reg"}


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


class HPEncoder:
    """One-hot for categorical values (strings, bools, None, lists); log10 for wide numeric ranges.

    A key whose observed values are all numbers is numeric; anything else is
    categorical over ``str(value)``. Unseen categories encode as all zeros.
    """

    def __init__(self) -> None:
        self.numeric: list[str] = []
        self.categorical: dict[str, list[str]] = {}
        self.columns: list[str] = []

    def fit(self, hps_list: Iterable[dict[str, Any]]) -> "HPEncoder":
        values: dict[str, list[Any]] = {}
        for hps in hps_list:
            for k, v in hps.items():
                values.setdefault(k, []).append(v)
        self.numeric, self.categorical = [], {}
        for k in sorted(values):
            vs = values[k]
            if all(_is_number(v) for v in vs):
                self.numeric.append(k)
            else:
                self.categorical[k] = sorted({str(v) for v in vs})
        self.columns = list(self.numeric) + [f"{k}={c}" for k, cats in self.categorical.items() for c in cats]
        return self

    def _num(self, k: str, v: Any) -> float:
        if not _is_number(v):
            return 0.0
        return math.log10(v + 1e-8) if k in LOG_KEYS else float(v)

    def transform(self, hps_list: Iterable[dict[str, Any]]) -> np.ndarray:
        rows = []
        for hps in hps_list:
            row = [self._num(k, hps.get(k)) for k in self.numeric]
            for k, cats in self.categorical.items():
                s = str(hps.get(k))
                row.extend(1.0 if s == c else 0.0 for c in cats)
            rows.append(row)
        return np.asarray(rows, dtype=np.float64)
