"""Phase 0 GPU sanity check: the rebuilt trainer must reach known accuracy on CIFAR-10.

Fine-tuning a pretrained ViT-S/16 on CIFAR-10 at 224px reaches about 97-98%
test accuracy within a few epochs. If our trainer gets far less, a strategy
or data bug remains. The check also exercises LoRA and gradual unfreezing on
a real GPU with mixed precision.

    python -m src.experiments.sanity_cifar10 --out results/sanity
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import torch
import typer

from src.models import (
    BackboneConfig,
    DatasetDomain,
    DatasetInfo,
    FinetuningStrategy,
    FinetuningType,
    MetricType,
    TrainingConfig,
)
from src.training.trial_runner import TrialRunner

app = typer.Typer(add_completion=False)

CIFAR10 = DatasetInfo(
    num_classes=10,
    num_samples=50000,
    image_size=(32, 32),
    domain=DatasetDomain.NATURAL,
    domain_description="(sanity check)",
    dataset_name="cifar10",
    primary_metric=MetricType.ACCURACY,
    validation_split=0.1,
)

# (name, backbone, strategy, extra strategy kwargs, epochs, batch, lr, expected minimum test accuracy)
TRIALS = [
    ("vit_s_full", "vit_small_patch16_224.augreg_in21k_ft_in1k", FinetuningType.FULL_FINETUNING, {}, 3, 128, 1e-4, 0.95),
    ("vit_s_lora", "vit_small_patch16_224.augreg_in21k_ft_in1k", FinetuningType.LORA, {"lora_rank": 16, "lora_alpha": 32.0}, 3, 128, 1e-3, 0.95),
    ("resnet50_gradual", "resnet50.a1_in1k", FinetuningType.GRADUAL_UNFREEZING, {"gradual_unfreeze_epochs": 1}, 4, 128, 1e-3, 0.90),
]


@app.command()
def main(
    out: str = "results/sanity",
    data_dir: str = "/tmp/data",
    only: str = typer.Option("", help="Comma-separated trial names to run (default: all)"),
    num_workers: int = 4,
):
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version(),
    }
    print(json.dumps(env))
    runner = TrialRunner(data_dir=data_dir, num_workers=num_workers)
    wanted = {s.strip() for s in only.split(",") if s.strip()}
    summary = {"env": env, "trials": {}}
    for name, variant, strategy, extra, epochs, batch, lr, expected in TRIALS:
        if wanted and name not in wanted:
            continue
        cfg = TrainingConfig(
            backbone=BackboneConfig(family=variant.split("_")[0], variant=variant, input_size=(224, 224)),
            strategy=FinetuningStrategy(strategy_type=strategy, learning_rate=lr, weight_decay=0.05, **extra),
            epochs=epochs,
            batch_size=batch,
            warmup_epochs=1,
            dropout=0.0,
            label_smoothing=0.1,
            early_stopping=False,
            seed=0,
        )
        try:
            r = runner.run(cfg, CIFAR10, trial_id=name)
            acc = r.test_metrics["accuracy"]
            summary["trials"][name] = {
                "passed": acc >= expected,
                "expected_min_test_acc": expected,
                "test_metrics": r.test_metrics,
                "best_val_acc": r.primary_metric_value,
                "val_curve": r.metric_history,
                "train_loss": r.train_loss_history,
                "seconds": r.training_time_seconds,
                "trainable_params": r.trainable_params,
                "total_params": r.total_params,
                "peak_memory_mb": r.peak_memory_mb,
            }
        except Exception as e:  # keep going so one failure doesn't hide the others
            summary["trials"][name] = {"passed": False, "error": f"{type(e).__name__}: {e}"}
        (out_dir / "sanity_summary.json").write_text(json.dumps(summary, indent=1))
        print(name, json.dumps(summary["trials"][name])[:400])

    ok = all(t.get("passed") for t in summary["trials"].values())
    print("SANITY", "PASSED" if ok else "FAILED")


if __name__ == "__main__":
    app()
