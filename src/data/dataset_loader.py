"""Dataset loading with leakage-free, seeded train/val/test splits.

Rules this module enforces:

* The **test** split is the dataset's official test split when one exists,
  otherwise a stratified hold-out carved from the data. It is only ever used
  for the final evaluation of a trial, never for selection.
* The **validation** split is always carved (stratified, seeded) from the
  training pool. Selection — best epoch, early stopping, which trial wins —
  uses validation only.
* A missing dataset is an error. There is no synthetic-data fallback.

Datasets are loaded *without* transforms and return ``(PIL.Image, int)``;
per-model transforms are applied later through :class:`TransformedSubset`,
so the same splits can be reused by trials that use different backbones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import ConcatDataset, Dataset
from torchvision import datasets as tvd

from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class DatasetNotFoundError(RuntimeError):
    """Raised when a dataset cannot be found or downloaded."""


@dataclass(frozen=True)
class _TorchvisionSpec:
    cls: Callable[..., Dataset]
    pool: Sequence[dict[str, Any]]
    test: Optional[Sequence[dict[str, Any]]]  # None -> carve a test split from the pool
    extra: dict[str, Any] = field(default_factory=dict)


# Name -> how to build the training pool and the test split.
_TORCHVISION: dict[str, _TorchvisionSpec] = {
    "cifar10": _TorchvisionSpec(tvd.CIFAR10, [{"train": True}], [{"train": False}]),
    "cifar100": _TorchvisionSpec(tvd.CIFAR100, [{"train": True}], [{"train": False}]),
    "mnist": _TorchvisionSpec(tvd.MNIST, [{"train": True}], [{"train": False}]),
    "fashion_mnist": _TorchvisionSpec(tvd.FashionMNIST, [{"train": True}], [{"train": False}]),
    "svhn": _TorchvisionSpec(tvd.SVHN, [{"split": "train"}], [{"split": "test"}]),
    "stanford_cars": _TorchvisionSpec(tvd.StanfordCars, [{"split": "train"}], [{"split": "test"}]),
    "fgvc_aircraft": _TorchvisionSpec(tvd.FGVCAircraft, [{"split": "trainval"}], [{"split": "test"}]),
    "flowers102": _TorchvisionSpec(tvd.Flowers102, [{"split": "train"}, {"split": "val"}], [{"split": "test"}]),
    "dtd": _TorchvisionSpec(tvd.DTD, [{"split": "train"}, {"split": "val"}], [{"split": "test"}]),
    "oxford_pets": _TorchvisionSpec(
        tvd.OxfordIIITPet,
        [{"split": "trainval"}],
        [{"split": "test"}],
        extra={"target_types": "category"},
    ),
    "eurosat": _TorchvisionSpec(tvd.EuroSAT, [{}], None),
}

SUPPORTED_DATASETS = sorted(_TORCHVISION)


def _extract_labels(ds: Dataset) -> np.ndarray:
    """Return integer labels for a dataset without decoding images where possible."""
    if isinstance(ds, ConcatDataset):
        return np.concatenate([_extract_labels(d) for d in ds.datasets])
    for attr in ("targets", "labels", "_labels"):
        if hasattr(ds, attr):
            return np.asarray(getattr(ds, attr), dtype=np.int64)
    if hasattr(ds, "_samples"):  # StanfordCars
        return np.asarray([lbl for _, lbl in ds._samples], dtype=np.int64)
    if hasattr(ds, "samples"):  # ImageFolder-like
        return np.asarray([lbl for _, lbl in ds.samples], dtype=np.int64)
    logger.warning(f"Extracting labels from {type(ds).__name__} by iteration (slow)")
    return np.asarray([int(ds[i][1]) for i in range(len(ds))], dtype=np.int64)


def _stratified_split(
    indices: np.ndarray, labels: np.ndarray, fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split ``indices`` into (keep, held_out) with ``fraction`` held out, stratified if possible."""
    if fraction <= 0:
        return indices, indices[:0]
    try:
        keep, held = train_test_split(
            indices, test_size=fraction, random_state=seed, stratify=labels
        )
    except ValueError:  # a class with too few samples to stratify
        logger.warning("Stratified split impossible (tiny classes); using a random split")
        keep, held = train_test_split(indices, test_size=fraction, random_state=seed)
    return np.sort(keep), np.sort(held)


class TransformedSubset(Dataset):
    """A view of ``base`` restricted to ``indices`` with its own transform.

    Images are converted to RGB, so grayscale datasets (MNIST) work with
    ImageNet-pretrained backbones.
    """

    def __init__(self, base: Dataset, indices: np.ndarray, transform: Optional[Callable] = None):
        self.base = base
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        img, label = self.base[int(self.indices[i])]
        if hasattr(img, "convert"):
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(label)


@dataclass
class DataSplits:
    """Index-based train/val/test splits over untransformed base datasets."""

    pool: Dataset  # train + val live here
    test_base: Dataset
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    pool_labels: np.ndarray
    test_labels: np.ndarray
    num_classes: int
    source: str

    @property
    def train_labels(self) -> np.ndarray:
        return self.pool_labels[self.train_idx]

    @property
    def val_labels(self) -> np.ndarray:
        return self.pool_labels[self.val_idx]

    def class_counts(self) -> np.ndarray:
        return np.bincount(self.train_labels, minlength=self.num_classes)

    def imbalance_ratio(self) -> float:
        counts = self.class_counts()
        counts = counts[counts > 0]
        return float(counts.max() / counts.min()) if len(counts) else 1.0

    def subsample_train(self, fraction: float, seed: int) -> np.ndarray:
        """Stratified subset of the training indices (for low-fidelity trials)."""
        if fraction >= 1.0:
            return self.train_idx
        _, kept = _stratified_split(self.train_idx, self.train_labels, fraction, seed)
        return kept

    def datasets(
        self,
        train_transform: Callable,
        eval_transform: Callable,
        train_fraction: float = 1.0,
        seed: int = 0,
    ) -> tuple[TransformedSubset, TransformedSubset, TransformedSubset]:
        train_idx = self.subsample_train(train_fraction, seed)
        return (
            TransformedSubset(self.pool, train_idx, train_transform),
            TransformedSubset(self.pool, self.val_idx, eval_transform),
            TransformedSubset(self.test_base, self.test_idx, eval_transform),
        )

    def summary(self) -> str:
        return (
            f"{self.source}: {len(self.train_idx)} train / {len(self.val_idx)} val / "
            f"{len(self.test_idx)} test, {self.num_classes} classes, "
            f"imbalance ratio {self.imbalance_ratio():.1f}"
        )


def _concat(parts: list[Dataset]) -> Dataset:
    return parts[0] if len(parts) == 1 else ConcatDataset(parts)


def _load_torchvision(name: str, root: Path, download: bool) -> tuple[Dataset, Optional[Dataset]]:
    spec = _TORCHVISION[name]
    try:
        pool = _concat([spec.cls(root=str(root), download=download, **spec.extra, **kw) for kw in spec.pool])
        test = (
            _concat([spec.cls(root=str(root), download=download, **spec.extra, **kw) for kw in spec.test])
            if spec.test is not None
            else None
        )
    except Exception as e:  # torchvision raises RuntimeError / OSError / HTTPError variants
        raise DatasetNotFoundError(f"Could not load torchvision dataset '{name}' under {root}: {e}") from e
    return pool, test


def _load_image_folder(root: Path) -> tuple[Dataset, Optional[Dataset]]:
    """``root/train`` (+ optional ``root/val``) and optional ``root/test``, or a flat ImageFolder."""
    if not root.exists():
        raise DatasetNotFoundError(f"Data directory does not exist: {root}")
    train_dir, val_dir, test_dir = root / "train", root / "val", root / "test"
    if train_dir.is_dir():
        parts = [tvd.ImageFolder(str(train_dir))]
        if val_dir.is_dir():
            parts.append(tvd.ImageFolder(str(val_dir)))
        pool = _concat(parts)
        test = tvd.ImageFolder(str(test_dir)) if test_dir.is_dir() else None
        return pool, test
    return tvd.ImageFolder(str(root)), None


def load_splits(
    dataset_name: Optional[str] = None,
    data_dir: Optional[str] = None,
    *,
    val_fraction: float = 0.2,
    test_fraction: float = 0.2,
    seed: int = 0,
    download: bool = True,
) -> DataSplits:
    """Build seeded train/val/test splits.

    ``dataset_name`` selects a supported torchvision dataset (stored under
    ``data_dir`` or ``./data``). Without a name, ``data_dir`` is read as an
    ImageFolder tree. Raises :class:`DatasetNotFoundError` if neither works.
    """
    if dataset_name:
        key = dataset_name.lower()
        if key not in _TORCHVISION:
            raise DatasetNotFoundError(
                f"Unknown dataset '{dataset_name}'. Supported: {', '.join(SUPPORTED_DATASETS)}; "
                "or pass data_dir pointing at an ImageFolder tree."
            )
        pool, test = _load_torchvision(key, Path(data_dir or "./data"), download)
        source = key
    elif data_dir:
        pool, test = _load_image_folder(Path(data_dir))
        source = str(data_dir)
    else:
        raise DatasetNotFoundError("Provide dataset_name or data_dir")

    pool_labels = _extract_labels(pool)
    all_idx = np.arange(len(pool_labels))

    if test is None:
        all_idx, test_idx = _stratified_split(all_idx, pool_labels, test_fraction, seed)
        test, test_labels = pool, pool_labels
    else:
        test_labels = _extract_labels(test)
        test_idx = np.arange(len(test_labels))

    train_idx, val_idx = _stratified_split(all_idx, pool_labels[all_idx], val_fraction, seed)
    num_classes = int(max(pool_labels.max(), test_labels.max()) + 1)

    splits = DataSplits(
        pool=pool,
        test_base=test,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        pool_labels=pool_labels,
        test_labels=test_labels,
        num_classes=num_classes,
        source=source,
    )
    logger.info(f"Loaded {splits.summary()}")
    return splits
