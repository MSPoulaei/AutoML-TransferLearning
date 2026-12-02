"""Shared fixtures: tiny synthetic ImageFolder datasets (3 colour classes)."""

import numpy as np
import pytest
from PIL import Image

CLASSES = 3  # also imported by tests


def _write_images(root, per_class, seed):
    rng = np.random.default_rng(seed)
    for c in range(CLASSES):
        d = root / f"class_{c}"
        d.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            # Each class has its own mean colour, so the task is learnable.
            base = np.zeros((32, 32, 3), dtype=np.uint8) + np.uint8(60 + 70 * c)
            noise = rng.integers(0, 40, size=(32, 32, 3), dtype=np.uint8)
            Image.fromarray(base + noise).save(d / f"{i}.png")


@pytest.fixture(scope="module")
def flat_folder(tmp_path_factory):
    root = tmp_path_factory.mktemp("flat")
    _write_images(root, per_class=30, seed=0)
    return root


@pytest.fixture(scope="module")
def split_folder(tmp_path_factory):
    root = tmp_path_factory.mktemp("split")
    _write_images(root / "train", per_class=24, seed=1)
    _write_images(root / "test", per_class=8, seed=2)
    return root
