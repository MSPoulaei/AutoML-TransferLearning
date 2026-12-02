"""Split hygiene and an end-to-end CPU training smoke test."""

import math

import numpy as np
import pytest

from src.data import DatasetNotFoundError, load_splits
from src.models import (
    BackboneConfig,
    DatasetDomain,
    DatasetInfo,
    FinetuningStrategy,
    FinetuningType,
    TrainingConfig,
)
from src.training.trial_runner import TrialRunner, compute_metrics, lr_multiplier

from .conftest import CLASSES


# ---------------------------------------------------------------- splits


def test_splits_are_disjoint_stratified_and_seeded(flat_folder):
    a = load_splits(data_dir=str(flat_folder), val_fraction=0.2, test_fraction=0.2, seed=7)
    b = load_splits(data_dir=str(flat_folder), val_fraction=0.2, test_fraction=0.2, seed=7)
    c = load_splits(data_dir=str(flat_folder), val_fraction=0.2, test_fraction=0.2, seed=8)
    tr, va, te = set(a.train_idx), set(a.val_idx), set(a.test_idx)
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(tr | va | te) == 90
    np.testing.assert_array_equal(a.train_idx, b.train_idx)
    assert not np.array_equal(a.train_idx, c.train_idx)
    # Stratified: every class is present in every split.
    for idx in (a.train_idx, a.val_idx, a.test_idx):
        assert len(np.unique(a.pool_labels[idx])) == CLASSES


def test_official_test_dir_is_used_as_test_split(split_folder):
    s = load_splits(data_dir=str(split_folder), seed=0)
    assert s.test_base is not s.pool
    assert len(s.test_idx) == 8 * CLASSES
    assert len(s.train_idx) + len(s.val_idx) == 24 * CLASSES


def test_low_fidelity_subsample_is_stratified(flat_folder):
    s = load_splits(data_dir=str(flat_folder), seed=0)
    sub = s.subsample_train(0.5, seed=0)
    assert set(sub) <= set(s.train_idx)
    assert len(np.unique(s.pool_labels[sub])) == CLASSES
    assert abs(len(sub) - len(s.train_idx) / 2) <= CLASSES


def test_missing_data_is_an_error_not_random_noise(tmp_path):
    with pytest.raises(DatasetNotFoundError):
        load_splits(data_dir=str(tmp_path / "nope"))
    with pytest.raises(DatasetNotFoundError):
        load_splits(dataset_name="imagenet")
    with pytest.raises(DatasetNotFoundError):
        load_splits()


# ---------------------------------------------------------------- pieces


def test_lr_schedule_warms_up_then_decays():
    total, warm = 100, 10
    m = [lr_multiplier(s, total, warm, "cosine") for s in range(total)]
    assert m[0] < m[5] < m[9] == pytest.approx(1.0)
    assert m[-1] == pytest.approx(0.01, abs=0.01)
    assert all(a >= b - 1e-12 for a, b in zip(m[warm:], m[warm + 1 :]))
    assert lr_multiplier(50, total, 0, "constant") == 1.0


def test_metrics_report_macro_f1_separately_from_accuracy():
    y = np.array([0, 0, 0, 0, 1])
    logits = np.array([[1, 0]] * 5, dtype=float)  # always predicts the majority class
    m = compute_metrics(y, logits)
    assert m["accuracy"] == pytest.approx(0.8)
    assert m["f1_score"] < 0.5


# ---------------------------------------------------------------- end to end


def _config(variant, strategy, **kw):
    return TrainingConfig(
        backbone=BackboneConfig(family="x", variant=variant, pretrained=False, input_size=(32, 32)),
        strategy=FinetuningStrategy(strategy_type=strategy, learning_rate=3e-3, **kw),
        epochs=3,
        batch_size=16,
        warmup_epochs=1,
        patience=5,
        seed=0,
    )


def _info():
    return DatasetInfo(
        num_classes=CLASSES,
        num_samples=96,
        image_size=(32, 32),
        domain=DatasetDomain.OTHER,
        domain_description="synthetic colour blobs",
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "variant,strategy",
    [
        ("resnet18", FinetuningType.FULL_FINETUNING),
        ("vit_tiny_patch16_224", FinetuningType.LORA),
        ("resnet18", FinetuningType.GRADUAL_UNFREEZING),
    ],
)
def test_trial_selects_on_val_and_touches_test_once(split_folder, monkeypatch, variant, strategy):
    runner = TrialRunner(data_dir=str(split_folder), device="cpu", num_workers=0)
    splits = runner.get_splits(_info(), seed=0)

    calls = []
    original = TrialRunner._evaluate

    def spy(self, model, loader, criterion):
        calls.append("test" if loader.dataset.base is splits.test_base else "val")
        return original(self, model, loader, criterion)

    monkeypatch.setattr(TrialRunner, "_evaluate", spy)
    kw = {"lora_rank": 4, "lora_alpha": 8} if strategy == FinetuningType.LORA else {}
    result = runner.run(_config(variant, strategy, **kw), _info())

    assert calls.count("test") == 1 and calls[-1] == "test", calls
    assert calls.count("val") == result.epochs_trained
    assert result.primary_metric_value == pytest.approx(max(result.metric_history))
    assert set(result.test_metrics) >= {"accuracy", "f1_score"}
    assert 0 < result.trainable_params <= result.total_params
    assert all(math.isfinite(x) for x in result.train_loss_history)


@pytest.mark.slow
def test_same_seed_gives_same_result(split_folder):
    runner = TrialRunner(data_dir=str(split_folder), device="cpu", num_workers=0)
    cfg = _config("resnet18", FinetuningType.HEAD_ONLY)
    a = runner.run(cfg, _info())
    b = runner.run(cfg, _info())
    assert a.metric_history == pytest.approx(b.metric_history)
    assert a.train_loss_history == pytest.approx(b.train_loss_history)
