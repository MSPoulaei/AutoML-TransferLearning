from .base import SearchMethod
from .model_based import MetaPrior, MetaPriorHyperband, RandomForestBO
from .simple import Hyperband, RandomSearch

METHODS: dict[str, type[SearchMethod]] = {
    m.name: m for m in (RandomSearch, Hyperband, RandomForestBO, MetaPrior, MetaPriorHyperband)
}

__all__ = ["SearchMethod", "METHODS", "RandomSearch", "Hyperband", "RandomForestBO", "MetaPrior", "MetaPriorHyperband"]
