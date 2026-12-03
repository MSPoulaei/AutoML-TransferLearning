"""Zoo datasets: three per specialist domain plus general controls, with seeded subsampling.

Train is capped per class (few-shot-ish: where priors matter most) and test is capped in total,
both stratified and seeded, so every backbone sees exactly the same images.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path("data/zoo")


@dataclass(frozen=True)
class ZooDataset:
    name: str
    domain: str
    description: str  # what the LLM is told at level L1 (no name)
    title: str  # the public dataset name, told at level L2
    load: Callable[[str], Any]  # split ("train" | "test") -> indexable of (image, label)


class _HF:
    def __init__(self, repo: str, split: str):
        from datasets import load_dataset

        self.ds = load_dataset(repo, split=split, cache_dir=str(ROOT / "hf"))
        self.labels = np.asarray(self.ds["label"])

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        r = self.ds[int(i)]
        return r["image"].convert("RGB"), int(r["label"])


class _MedMNIST:
    def __init__(self, flag: str, split: str):
        import medmnist

        cls = getattr(medmnist, medmnist.INFO[flag]["python_class"])
        root = ROOT / "medmnist"
        root.mkdir(parents=True, exist_ok=True)
        self.ds = cls(split=split, size=128, download=True, root=str(root))
        self.labels = np.asarray(self.ds.labels).reshape(-1)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        img, y = self.ds[int(i)]
        return img.convert("RGB"), int(np.asarray(y).reshape(-1)[0])


class _TV:
    def __init__(self, cls_name: str, split: str):
        import torchvision

        cls = getattr(torchvision.datasets, cls_name)
        root = str(ROOT / "torchvision")
        if cls_name == "Flowers102":  # its train split has 10 images per class; use train+val
            parts = [cls(root, split=s, download=True) for s in (["train", "val"] if split == "train" else ["test"])]
        elif cls_name == "DTD":
            parts = [cls(root, split=s, download=True) for s in (["train", "val"] if split == "train" else ["test"])]
        else:  # CIFAR100
            parts = [cls(root, train=(split == "train"), download=True)]
        self.parts = parts
        self.index = [(p, j) for p in parts for j in range(len(p))]
        self.labels = np.concatenate([np.asarray(getattr(p, "_labels", getattr(p, "targets", None))) for p in parts])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        p, j = self.index[int(i)]
        img, y = p[j]
        return img.convert("RGB"), int(y)


DATASETS = {
    d.name: d
    for d in [
        ZooDataset("eurosat", "remote sensing", "Sentinel-2 satellite image patches (RGB), one class per land-use or land-cover type", "EuroSAT", lambda s: _HF("timm/eurosat-rgb", s)),
        ZooDataset("resisc45", "remote sensing", "aerial image patches, one class per scene type (airport, forest, harbor, ...)", "NWPU-RESISC45", lambda s: _HF("timm/resisc45", s)),
        ZooDataset("pneumonia", "medical", "pediatric chest X-ray images, normal vs pneumonia", "PneumoniaMNIST (MedMNIST)", lambda s: _MedMNIST("pneumoniamnist", s)),
        ZooDataset("derma", "medical", "dermatoscopic images of skin lesions, one class per lesion type", "DermaMNIST (HAM10000)", lambda s: _MedMNIST("dermamnist", s)),
        ZooDataset("blood", "medical", "microscope images of individual blood cells, one class per cell type", "BloodMNIST", lambda s: _MedMNIST("bloodmnist", s)),
        ZooDataset("cub", "biology", "photos of birds, one class per bird species", "CUB-200-2011", lambda s: _HF("bentrevett/caltech-ucsd-birds-200-2011", s)),
        ZooDataset("flowers", "biology", "photos of flowers, one class per flower species", "Oxford Flowers-102", lambda s: _TV("Flowers102", s)),
        ZooDataset("pets", "biology", "photos of cats and dogs, one class per breed", "Oxford-IIIT Pet", lambda s: _HF("timm/oxford-iiit-pet", s)),
        ZooDataset("dtd", "general", "photos of textures, one class per describable texture attribute", "Describable Textures Dataset (DTD)", lambda s: _TV("DTD", s)),
        ZooDataset("cifar100", "general", "small low-resolution photos of everyday objects and animals, 100 classes", "CIFAR-100", lambda s: _TV("CIFAR100", s)),
    ]
}


def subsample(labels: np.ndarray, per_class: int | None, total: int | None, seed: int) -> np.ndarray:
    """Seeded, stratified indices: at most ``per_class`` per class, then at most ``total`` overall."""
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(labels):
        members = np.flatnonzero(labels == c)
        rng.shuffle(members)
        idx.extend(members[: per_class or len(members)])
    idx = np.asarray(sorted(idx))
    if total and len(idx) > total:
        # proportional stratified cut
        keep = []
        frac = total / len(idx)
        for c in np.unique(labels[idx]):
            m = idx[labels[idx] == c]
            keep.extend(rng.choice(m, size=max(1, int(round(frac * len(m)))), replace=False))
        idx = np.asarray(sorted(keep))
    return idx
