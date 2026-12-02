"""Load the Quick-Tune meta-dataset (Pineda Arango et al., ICLR 2024) as replay tasks.

The meta-dataset holds learning curves for fine-tuning 24 timm models on 86
Meta-Album datasets, in three sizes (micro / mini / extended). For every
dataset there is a pool of 129-327 randomly sampled configurations, each with
per-epoch validation top-1, train time and eval time, for up to 50 epochs.

Licensing: neither the Quick-Tune repository nor the hosting repository
declares a license, and the underlying Meta-Album datasets have per-dataset
licenses. We therefore never redistribute the files. :func:`download` fetches
them from the authors' URLs into a local, gitignored folder.
"""

from __future__ import annotations

import json
import urllib.request
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.utils.logging_config import get_logger

logger = get_logger(__name__)

SPLITS = ("micro", "mini", "extended")
DEFAULT_ROOT = Path("data/quicktune_metadataset")
_URL = "https://raw.githubusercontent.com/sebastianpinedaar/hpo-data/refs/heads/main/{split}.zip"

# Wall-clock budgets (seconds) used by Quick-Tune's own experiment scripts
# (bash_scripts/run_{micro,mini,extended}.sh: --budget_limit).
QUICKTUNE_BUDGETS = {"micro": 3600.0, "mini": 14400.0, "extended": 57600.0}
MAX_EPOCHS = 50

# Hyper-parameters that define a configuration (the Quick-Tune search space).
# Bookkeeping fields (paths, seeds, run names, observed results) are excluded.
HP_KEYS = (
    "model",
    "lr",
    "opt",
    "opt_betas",
    "momentum",
    "sched",
    "batch_size",
    "weight_decay",
    "drop",
    "smoothing",
    "mixup",
    "mixup_prob",
    "cutmix",
    "auto_augment",
    "random_augment",
    "trivial_augment",
    "ra_num_ops",
    "ra_magnitude",
    "linear_probing",
    "pct_to_freeze",
    "layer_decay",
    "stoch_norm",
    "sp_reg",
    "delta_reg",
    "bss_reg",
    "cotuning_reg",
    "warmup_epochs",
    "warmup_lr",
    "clip_grad",
    "decay_epochs",
    "decay_rate",
    "patience_epochs",
)


@dataclass(frozen=True)
class ConfigRecord:
    """One configuration in a task's pool, with its full recorded learning curve."""

    config_id: str
    hps: dict[str, Any]
    curve: tuple[float, ...]  # validation top-1 in [0, 1], one value per epoch
    epoch_cost: tuple[float, ...]  # seconds per epoch (train + eval)
    diverged: bool = False

    @property
    def n_epochs(self) -> int:
        return len(self.curve)

    @property
    def best(self) -> float:
        return max(self.curve)

    def cost_until(self, epoch: int) -> float:
        """Seconds to train from scratch up to ``epoch`` (1-based, inclusive)."""
        return float(sum(self.epoch_cost[:epoch]))


@dataclass
class ReplayTask:
    """A dataset with its pool of configurations."""

    name: str  # e.g. "mtlbm/micro/set1/PNU"
    split: str
    num_classes: int
    configs: list[ConfigRecord] = field(default_factory=list)

    @property
    def short_name(self) -> str:
        return self.name.rsplit("/", 1)[-1]

    @property
    def best_value(self) -> float:
        return max(c.best for c in self.configs)

    @property
    def worst_value(self) -> float:
        return min(c.best for c in self.configs)

    def by_id(self) -> dict[str, ConfigRecord]:
        return {c.config_id: c for c in self.configs}


def download(root: Path = DEFAULT_ROOT, splits: tuple[str, ...] = SPLITS) -> None:
    """Fetch and unzip the meta-dataset splits that are not present yet."""
    root.mkdir(parents=True, exist_ok=True)
    for split in splits:
        if (root / split / "eval_top1.json").exists():
            continue
        archive = root / f"{split}.zip"
        logger.info(f"Downloading Quick-Tune meta-dataset '{split}'")
        urllib.request.urlretrieve(_URL.format(split=split), archive)
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():  # refuse path traversal in archive members
                if member.startswith("/") or ".." in Path(member).parts:
                    raise ValueError(f"Unsafe path in archive: {member}")
            zf.extractall(root)


@lru_cache(maxsize=8)
def load_tasks(split: str, root: str = str(DEFAULT_ROOT)) -> tuple[ReplayTask, ...]:
    """Parse one split into replay tasks (cached per process).

    Smoke-test runs (``test_mode``, one epoch) are dropped. Diverged runs are
    kept: a diverging configuration is a real outcome a method has to pay for.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    d = Path(root) / split
    if not (d / "eval_top1.json").exists():
        raise FileNotFoundError(f"{d} missing; run src.benchmark.quicktune_data.download() first")

    def load(name: str):
        with open(d / f"{name}.json") as f:
            return json.load(f)

    top1, train_time, eval_time, args = load("eval_top1"), load("train_time"), load("eval_time"), load("args")

    tasks = []
    dropped = 0
    for ds_name in sorted(top1):
        configs = []
        num_classes = 0
        for cid, curve in top1[ds_name].items():
            a = args.get(cid)
            if a is None or a.get("test_mode") or a.get("epochs") == 1:
                dropped += 1
                continue
            n = min(len(curve), len(train_time[ds_name][cid]), len(eval_time[ds_name][cid]), MAX_EPOCHS)
            if n == 0:
                dropped += 1
                continue
            costs = tuple(
                float(t) + float(e) for t, e in zip(train_time[ds_name][cid][:n], eval_time[ds_name][cid][:n])
            )
            configs.append(
                ConfigRecord(
                    config_id=cid,
                    hps={k: a.get(k) for k in HP_KEYS},
                    curve=tuple(float(x) / 100.0 for x in curve[:n]),
                    epoch_cost=costs,
                    diverged=bool(a.get("invalid_loss_value")),
                )
            )
            num_classes = int(a.get("num_classes") or num_classes)
        tasks.append(ReplayTask(name=ds_name, split=split, num_classes=num_classes, configs=configs))
    logger.info(
        f"Quick-Tune {split}: {len(tasks)} tasks, {sum(len(t.configs) for t in tasks)} configs "
        f"({dropped} smoke-test runs dropped)"
    )
    return tuple(tasks)
