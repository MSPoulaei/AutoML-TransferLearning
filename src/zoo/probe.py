"""Ground truth for the zoo: linear-probe and kNN accuracy of every backbone on every dataset.

Frozen features are cheap (one forward pass per image), need no hyperparameter search beyond
the probe's regularization, and rank backbones the way transferability studies do. They are a
proxy for fine-tuned accuracy; full fine-tuning on a subset is a later check.

    python -m src.zoo.probe --datasets all --backbones all          # resumable; caches features
    python -m src.zoo.probe --datasets eurosat --backbones resnet50_in1k,remoteclip_vitb32

Features are cached in data/zoo_features/<dataset>__<backbone>.npz; results are appended to
results/zoo/probe.jsonl (one row per dataset x backbone).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import typer

from .backbones import ZOO
from .backbones import load as load_backbone
from .data import DATASETS, subsample

app = typer.Typer(add_completion=False)
FEATS = Path("data/zoo_features")
OUT = Path("results/zoo/probe.jsonl")


class _Subset(torch.utils.data.Dataset):
    def __init__(self, base, idx, preprocess):
        self.base, self.idx, self.pre = base, idx, preprocess

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        img, y = self.base[self.idx[i]]
        return self.pre(img), y


@torch.no_grad()
def extract(encode, preprocess, base, idx, device, batch_size, workers) -> tuple[np.ndarray, np.ndarray]:
    loader = torch.utils.data.DataLoader(_Subset(base, idx, preprocess), batch_size=batch_size, num_workers=workers)
    xs, ys = [], []
    for x, y in loader:
        f = encode(x.to(device))
        xs.append(f.float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(xs), np.concatenate(ys)


def probe(Xtr, ytr, Xte, yte, seed: int = 0) -> dict:
    """Logistic regression (C picked by 3-fold CV on train) and cosine kNN (k=10)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    n_splits = int(min(3, np.bincount(ytr).min())) if len(np.unique(ytr)) > 1 else 2
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    grid = GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1, 1.0]},
                        cv=StratifiedKFold(max(2, n_splits), shuffle=True, random_state=seed), n_jobs=-1)
    grid.fit(Xtr, ytr)
    lin = float((grid.predict(Xte) == yte).mean())
    norm = lambda a: a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)  # noqa: E731
    knn = KNeighborsClassifier(n_neighbors=min(10, len(ytr)), metric="cosine").fit(norm(Xtr), ytr)
    return {"linear_acc": lin, "knn_acc": float((knn.predict(norm(Xte)) == yte).mean()),
            "C": grid.best_params_["logisticregression__C"]}


@app.command()
def main(
    datasets: str = typer.Option("all"),
    backbones: str = typer.Option("all"),
    train_per_class: int = typer.Option(50),
    test_total: int = typer.Option(2000),
    seed: int = typer.Option(0),
    batch_size: int = typer.Option(64),
    workers: int = typer.Option(4),
    threads: int = typer.Option(0, help="torch CPU threads (0 = default)"),
    out: Path = typer.Option(OUT),
):
    if threads:
        torch.set_num_threads(threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds_names = list(DATASETS) if datasets == "all" else datasets.split(",")
    bb_names = list(ZOO) if backbones == "all" else backbones.split(",")
    out.parent.mkdir(parents=True, exist_ok=True)
    FEATS.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["dataset"], r["backbone"]))
    for dn in ds_names:
        d = DATASETS[dn]
        splits = None
        for bn in bb_names:
            if (dn, bn) in done:
                continue
            cache = FEATS / f"{dn}__{bn}.npz"
            t0 = time.time()
            if cache.exists():
                z = np.load(cache)
                Xtr, ytr, Xte, yte = z["Xtr"], z["ytr"], z["Xte"], z["yte"]
            else:
                if splits is None:
                    tr, te = d.load("train"), d.load("test")
                    splits = (tr, subsample(tr.labels, train_per_class, None, seed), te, subsample(te.labels, None, test_total, seed))
                tr, itr, te, ite = splits
                encode, pre = load_backbone(bn, device)
                Xtr, ytr = extract(encode, pre, tr, itr, device, batch_size, workers)
                Xte, yte = extract(encode, pre, te, ite, device, batch_size, workers)
                np.savez_compressed(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
                del encode
            t_feat = time.time() - t0
            res = probe(Xtr, ytr, Xte, yte, seed)
            row = {"dataset": dn, "backbone": bn, "domain": d.domain, "backbone_domain": ZOO[bn].domain,
                   "n_train": int(len(ytr)), "n_test": int(len(yte)), "n_classes": int(len(np.unique(ytr))),
                   **res, "feature_seconds": round(t_feat, 1), "device": device}
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            typer.echo(f"{dn:10s} {bn:22s} linear {res['linear_acc']:.3f}  knn {res['knn_acc']:.3f}  ({t_feat:.0f}s)")


if __name__ == "__main__":
    app()
