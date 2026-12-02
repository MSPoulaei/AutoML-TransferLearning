"""Run one fine-tuning trial: (backbone, strategy, hyper-parameters) -> metrics.

Protocol:

1. Seed everything from ``config.seed``.
2. Train on the (optionally sub-sampled) train split; after each epoch,
   score the **validation** split. Best epoch and early stopping use validation only.
3. Restore the best weights and score the **test** split once.

The runner is synchronous and self-contained so it can run inside a remote
worker (Kaggle/Colab) as well as in-process.
"""

from __future__ import annotations

import gc
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score
from timm.data import Mixup, create_transform, resolve_data_config
from timm.loss import SoftTargetCrossEntropy
from torch.utils.data import DataLoader

from src.data import DataSplits, load_splits
from src.models import DatasetInfo, MetricType, TrainingConfig, TrainingResult
from src.utils.logging_config import get_logger
from src.utils.seeding import seed_worker, set_seed

from .strategies import (
    apply_strategy,
    count_params,
    param_groups,
    set_frozen_norm_eval,
    unfreeze_next_group,
)

logger = get_logger(__name__)

# Class-weighted loss is switched on from the *measured* label distribution.
IMBALANCE_RATIO_FOR_WEIGHTED_LOSS = 3.0


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def pick_device(device: Optional[str] = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def lr_multiplier(step: int, total_steps: int, warmup_steps: int, kind: str) -> float:
    """Linear warmup, then cosine (to 1% of the peak), constant, or step decay."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    if kind == "constant":
        return 1.0
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    if kind == "step":
        return 0.1 ** int(progress * 3)
    return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))


def compute_metrics(y_true: np.ndarray, logits: np.ndarray) -> dict[str, float]:
    """Accuracy, macro-F1, macro precision/recall, balanced accuracy and top-5 accuracy."""
    y_pred = logits.argmax(axis=1)
    k = min(5, logits.shape[1])
    topk = np.argsort(-logits, axis=1)[:, :k]
    return {
        MetricType.ACCURACY.value: float((y_pred == y_true).mean()),
        MetricType.F1_SCORE.value: float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        MetricType.PRECISION.value: float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        MetricType.RECALL.value: float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        MetricType.TOP_K_ACCURACY.value: float((topk == y_true[:, None]).any(axis=1).mean()),
    }


def forward_flops_per_sample(model: nn.Module, input_size: tuple[int, int, int], device) -> Optional[float]:
    """Forward FLOPs for one sample, counted with PyTorch's built-in FlopCounterMode."""
    try:
        from torch.utils.flop_counter import FlopCounterMode

        was_training = model.training
        model.eval()
        x = torch.zeros((1, *input_size), device=device)
        counter = FlopCounterMode(display=False)
        with torch.no_grad(), counter:
            model(x)
        model.train(was_training)
        return float(counter.get_total_flops())
    except Exception as e:  # FLOP counting is best-effort
        logger.warning(f"FLOP counting failed: {e}")
        return None


def _create_backbone(config: TrainingConfig, num_classes: int) -> nn.Module:
    """timm model at the requested resolution (ViT-style models get ``img_size``)."""
    kwargs = dict(pretrained=config.backbone.pretrained, num_classes=num_classes, drop_rate=config.dropout)
    img = config.backbone.input_size
    try:
        return timm.create_model(config.backbone.variant, img_size=img, **kwargs)
    except TypeError:  # CNNs take any resolution and have no img_size argument
        return timm.create_model(config.backbone.variant, **kwargs)


# ----------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------


class TrialRunner:
    """Runs trials. Data splits are cached per (dataset, seed, split fractions)."""

    def __init__(
        self,
        data_dir: Optional[str] = None,
        device: Optional[str] = None,
        num_workers: int = 4,
        output_dir: Optional[str] = None,
        save_checkpoints: bool = False,
        progress_callback: Optional[Callable[[dict], None]] = None,
    ):
        self.data_dir = data_dir
        self.device = pick_device(device)
        self.num_workers = num_workers
        self.output_dir = Path(output_dir) if output_dir else None
        self.save_checkpoints = save_checkpoints
        self.progress_callback = progress_callback
        self._splits_cache: dict[tuple, DataSplits] = {}
        logger.info(f"TrialRunner on {self.device}")

    # -- data ---------------------------------------------------------------

    def get_splits(self, dataset_info: DatasetInfo, seed: int) -> DataSplits:
        key = (dataset_info.dataset_name, self.data_dir, seed, dataset_info.validation_split)
        if key not in self._splits_cache:
            self._splits_cache[key] = load_splits(
                dataset_info.dataset_name,
                self.data_dir,
                val_fraction=dataset_info.validation_split,
                seed=seed,
            )
        return self._splits_cache[key]

    def _loader(self, ds, batch_size: int, train: bool, seed: int) -> DataLoader:
        g = torch.Generator()
        g.manual_seed(seed)
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=train,
            drop_last=train and len(ds) > batch_size,
            num_workers=self.num_workers,
            pin_memory=self.device.type == "cuda",
            worker_init_fn=seed_worker,
            generator=g,
            persistent_workers=False,
        )

    # -- main entry ----------------------------------------------------------

    def run(self, config: TrainingConfig, dataset_info: DatasetInfo, trial_id: str = "trial") -> TrainingResult:
        try:
            return self._run(config, dataset_info, trial_id)
        finally:
            # Release accelerator memory between trials, also when training failed.
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _run(self, config: TrainingConfig, dataset_info: DatasetInfo, trial_id: str) -> TrainingResult:
        start = time.time()
        set_seed(config.seed)
        splits = self.get_splits(dataset_info, config.seed)
        num_classes = splits.num_classes

        # Model + transforms. The data config (resolution, mean/std, crop) comes
        # from the timm model itself, so CLIP/DINOv2 get their own normalization.
        model = _create_backbone(config, num_classes)
        data_cfg = resolve_data_config({}, model=model)
        h, w = config.backbone.input_size
        data_cfg["input_size"] = (3, h, w)
        train_tf = create_transform(**data_cfg, is_training=True)
        eval_tf = create_transform(**data_cfg, is_training=False)
        train_ds, val_ds, test_ds = splits.datasets(train_tf, eval_tf, config.train_fraction, config.seed)

        model, state = apply_strategy(model, config.strategy, dropout=config.dropout)
        model = model.to(self.device)
        trainable_params, total_params = count_params(model)
        flops = forward_flops_per_sample(model, data_cfg["input_size"], self.device)

        train_loader = self._loader(train_ds, config.batch_size, True, config.seed)
        val_loader = self._loader(val_ds, config.batch_size, False, config.seed)
        test_loader = self._loader(test_ds, config.batch_size, False, config.seed)

        optimizer = self._make_optimizer(model, config)
        steps_per_epoch = max(1, len(train_loader))
        total_steps = config.epochs * steps_per_epoch
        warmup_steps = min(config.warmup_epochs * steps_per_epoch, total_steps // 2)

        criterion, mixup = self._make_loss(config, splits, num_classes)
        eval_criterion = nn.CrossEntropyLoss()
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        if use_amp:
            torch.cuda.reset_peak_memory_stats(self.device)

        primary = dataset_info.primary_metric.value
        history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "metric": []}
        best_metric, best_epoch, best_state, best_val_metrics = -math.inf, 0, None, {}
        no_improve, stopped_early, step = 0, False, 0
        unfreeze_every = config.strategy.gradual_unfreeze_epochs or 1

        for epoch in range(1, config.epochs + 1):
            # --- train
            model.train()
            set_frozen_norm_eval(model, force=config.strategy.freeze_bn)
            running, n_batches, skipped = 0.0, 0, 0
            for x, y in train_loader:
                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                if mixup is not None:
                    x, y = mixup(x, y)
                mult = lr_multiplier(step, total_steps, warmup_steps, config.scheduler.lower())
                for g in optimizer.param_groups:
                    g["lr"] = g["initial_lr"] * mult
                optimizer.zero_grad(set_to_none=True)
                ctx = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
                with ctx:
                    loss = criterion(model(x), y)
                step += 1
                if not torch.isfinite(loss):
                    skipped += 1
                    continue
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(optimizer)
                scaler.update()
                running += loss.item()
                n_batches += 1
            if skipped:
                logger.warning(f"Epoch {epoch}: skipped {skipped} batches with non-finite loss")
            if n_batches == 0:
                raise FloatingPointError("Every batch in the epoch had a non-finite loss (diverged)")
            train_loss = running / n_batches

            # --- validate (selection signal)
            val_loss, val_metrics = self._evaluate(model, val_loader, eval_criterion)
            metric = val_metrics[primary]
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["metric"].append(metric)
            logger.info(
                f"[{trial_id}] epoch {epoch}/{config.epochs} train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} val_{primary}={metric:.4f}"
            )
            if self.progress_callback:
                self.progress_callback(
                    {"trial_id": trial_id, "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "metric": metric}
                )

            if metric > best_metric + 1e-6:
                best_metric, best_epoch, no_improve = metric, epoch, 0
                best_val_metrics = val_metrics
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            else:
                no_improve += 1
                if config.early_stopping and no_improve >= config.patience:
                    stopped_early = True
                    logger.info(f"[{trial_id}] early stop at epoch {epoch}")
                    break

            if state.can_unfreeze and epoch % unfreeze_every == 0 and epoch < config.epochs:
                newly = unfreeze_next_group(model, state)
                for g in param_groups(model, config.strategy, config.strategy.learning_rate, names=newly):
                    optimizer.add_param_group(g)

        # --- final test with the best (validation-selected) weights
        if best_state is not None:
            model.load_state_dict(best_state)
        _, test_metrics = self._evaluate(model, test_loader, eval_criterion)
        peak_mb = torch.cuda.max_memory_allocated(self.device) / 2**20 if use_amp else None

        model_path = None
        if self.save_checkpoints and self.output_dir is not None:
            path = self.output_dir / trial_id / "model.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": best_state, "config": config.model_dump(mode="json")}, path)
            model_path = str(path)

        size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20
        epochs_trained = len(history["metric"])
        n_train = len(train_ds)
        result = TrainingResult(
            config=config,
            train_loss=history["train_loss"][-1],
            val_loss=history["val_loss"][-1],
            primary_metric_value=best_metric,
            primary_metric_name=dataset_info.primary_metric,
            secondary_metrics={k: v for k, v in best_val_metrics.items() if k != primary},
            epochs_trained=epochs_trained,
            best_epoch=best_epoch,
            training_time_seconds=time.time() - start,
            stopped_early=stopped_early,
            total_flops=(3 * flops * n_train * epochs_trained) if flops else 0.0,
            flops_per_epoch=(3 * flops * n_train) if flops else 0.0,
            inference_flops=(flops * len(val_ds) * epochs_trained) if flops else 0.0,
            inference_flops_per_sample=flops or 0.0,
            train_loss_history=history["train_loss"],
            val_loss_history=history["val_loss"],
            metric_history=history["metric"],
            model_path=model_path,
            model_size_mb=size_mb,
            val_metrics=best_val_metrics,
            test_metrics=test_metrics,
            seed=config.seed,
            trainable_params=trainable_params,
            total_params=total_params,
            forward_flops_per_sample=flops,
            peak_memory_mb=peak_mb,
            num_train_samples=n_train,
        )
        logger.info(
            f"[{trial_id}] done in {result.training_time_seconds:.0f}s: best val_{primary}="
            f"{best_metric:.4f} (epoch {best_epoch}), test_{primary}={test_metrics[primary]:.4f}"
        )
        return result

    # -- pieces --------------------------------------------------------------

    def _make_optimizer(self, model: nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
        groups = param_groups(model, config.strategy, config.strategy.learning_rate)
        name = config.optimizer.lower()
        if name == "sgd":
            return torch.optim.SGD(groups, lr=config.strategy.learning_rate, momentum=0.9, nesterov=True)
        if name == "adam":
            return torch.optim.Adam(groups, lr=config.strategy.learning_rate)
        return torch.optim.AdamW(groups, lr=config.strategy.learning_rate)

    def _make_loss(self, config: TrainingConfig, splits: DataSplits, num_classes: int):
        if config.mixup_alpha > 0 or config.cutmix_alpha > 0:
            mixup = Mixup(
                mixup_alpha=config.mixup_alpha,
                cutmix_alpha=config.cutmix_alpha,
                label_smoothing=config.label_smoothing,
                num_classes=num_classes,
            )
            return SoftTargetCrossEntropy(), mixup
        weight = None
        if splits.imbalance_ratio() > IMBALANCE_RATIO_FOR_WEIGHTED_LOSS:
            counts = np.clip(splits.class_counts(), 1, None).astype(np.float32)
            weight = torch.tensor(counts.sum() / (num_classes * counts), device=self.device)
            logger.info(f"Imbalance ratio {splits.imbalance_ratio():.1f}: using class-weighted loss")
        return nn.CrossEntropyLoss(weight=weight, label_smoothing=config.label_smoothing), None

    @torch.no_grad()
    def _evaluate(self, model: nn.Module, loader: DataLoader, criterion: nn.Module) -> tuple[float, dict[str, float]]:
        model.eval()
        total_loss, n = 0.0, 0
        logits_all, labels_all = [], []
        ctx = torch.autocast("cuda", dtype=torch.float16) if self.device.type == "cuda" else nullcontext()
        for x, y in loader:
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            with ctx:
                out = model(x)
            out = out.float()
            total_loss += criterion(out, y).item() * y.size(0)
            n += y.size(0)
            logits_all.append(out.cpu().numpy())
            labels_all.append(y.cpu().numpy())
        logits = np.concatenate(logits_all)
        labels = np.concatenate(labels_all)
        return total_loss / max(n, 1), compute_metrics(labels, logits)
