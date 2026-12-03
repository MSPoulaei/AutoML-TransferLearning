from .base import SearchMethod
from .model_based import MetaPrior, MetaPriorHyperband, RandomForestBO
from .quicktune import QuickTune, QuickTuneNoCost
from .simple import Hyperband, RandomSearch
from .tpe import BOHB, TPE

METHODS: dict[str, type[SearchMethod]] = {
    m.name: m for m in (RandomSearch, Hyperband, TPE, BOHB, RandomForestBO, MetaPrior, MetaPriorHyperband, QuickTune, QuickTuneNoCost)
}

__all__ = [
    "SearchMethod", "METHODS", "RandomSearch", "Hyperband", "TPE", "BOHB",
    "RandomForestBO", "MetaPrior", "MetaPriorHyperband", "QuickTune", "QuickTuneNoCost",
]
