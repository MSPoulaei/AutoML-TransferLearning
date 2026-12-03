"""Zoo subsampling and LLM prompt levels (no downloads, no model weights)."""

import numpy as np

from src.zoo.backbones import ZOO
from src.zoo.data import DATASETS, subsample
from src.zoo.llm_rank import N_CLASSES, borda, describe


def test_subsample_is_seeded_stratified_and_capped():
    labels = np.repeat(np.arange(5), [100, 3, 40, 60, 10])
    a = subsample(labels, per_class=20, total=None, seed=0)
    assert np.array_equal(a, subsample(labels, per_class=20, total=None, seed=0))
    counts = np.bincount(labels[a], minlength=5)
    assert counts.tolist() == [20, 3, 20, 20, 10]
    b = subsample(labels, per_class=None, total=50, seed=1)
    assert 45 <= len(b) <= 55 and set(labels[b]) == set(range(5))


def test_levels_reveal_only_what_they_should_and_every_dataset_is_described():
    assert set(N_CLASSES) == set(DATASETS)
    for name, d in DATASETS.items():
        l0, l1, l2 = (describe(name, lv) for lv in ("L0", "L1", "L2"))
        assert d.description not in l0 and d.title not in l0
        assert d.description in l1 and d.title not in l1
        assert d.title in l2
        assert all(b in l0 for b in ZOO)  # backbone descriptions are always given


def test_every_specialist_domain_has_datasets():
    domains = {d.domain for d in DATASETS.values()}
    assert {b.domain for b in ZOO.values()} - {"general"} <= domains


def test_borda_combines_orders():
    assert borda(["a", "b", "c"], ["a", "c", "b"], ["b", "a", "c"]) == ["a", "b", "c"]
