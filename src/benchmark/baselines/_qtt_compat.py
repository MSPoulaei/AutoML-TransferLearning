"""Compatibility fixes so QTT (quicktunetool 0.0.4) runs correctly. Both are behaviour-preserving.

1. QTT builds its preprocessor with ``ColumnTransformer(..., force_int_remainder_cols=False)``.
   scikit-learn 1.9 removed that argument, and ``False`` was already the new
   default behaviour, so we drop it. This applies only when the installed
   scikit-learn rejects the argument.
2. ``CostPredictor`` logs with ``print_freq = len(train_loader) // 10``, which
   is 0 for fewer than 10 batches and raises ``ZeroDivisionError``.
   ``PerfPredictor`` already guards this with ``max(..., 1)``; we apply the
   same clamp to ``MetricLogger.log_every``.

Both patches only touch names inside QTT's own modules, and applying them
twice is harmless.
"""

import inspect

from sklearn.compose import ColumnTransformer

_ACCEPTS = "force_int_remainder_cols" in inspect.signature(ColumnTransformer.__init__).parameters
_applied = False


def _column_transformer(*args, **kwargs):
    kwargs.pop("force_int_remainder_cols", None)
    return ColumnTransformer(*args, **kwargs)


def apply() -> None:
    global _applied
    if _applied:
        return
    import qtt.predictors.data as qtt_data
    from qtt.predictors.utils import MetricLogger

    if not _ACCEPTS:
        qtt_data.ColumnTransformer = _column_transformer

    original = MetricLogger.log_every

    def log_every(self, iterable, print_freq, header=None, logger=None):
        return original(self, iterable, max(1, int(print_freq)), header, logger)

    MetricLogger.log_every = log_every
    _applied = True
