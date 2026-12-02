"""Invariants of every fine-tuning strategy on every backbone family in the zoo.

These tests guard the research results: each strategy must train exactly the
parameters its name promises, or raise. It must never fall back silently.
"""

import pytest
import timm
import torch
import torch.nn as nn

from src.models import FinetuningStrategy, FinetuningType
from src.training.strategies import (
    StrategyNotApplicableError,
    apply_strategy,
    head_module_names,
    is_under,
    layer_groups,
    param_groups,
    set_frozen_norm_eval,
    unfreeze_next_group,
)

NUM_CLASSES = 5

# One small representative per family in config/default_config.yaml, plus a foundation ViT.
CNNS = ["resnet18", "efficientnet_b0", "mobilenetv3_small_100", "regnety_002", "densenet121"]
TRANSFORMERS = ["vit_tiny_patch16_224", "deit_tiny_patch16_224", "swin_tiny_patch4_window7_224", "convnext_tiny"]
ALL = CNNS + TRANSFORMERS


_model_cache: dict[str, dict] = {}


def make(name: str) -> nn.Module:
    """Fresh model per call, built from cached random weights (no downloads)."""
    m = timm.create_model(name, pretrained=False, num_classes=NUM_CLASSES)
    if name not in _model_cache:
        _model_cache[name] = {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(_model_cache[name])
    return m


def strat(t: FinetuningType, **kw) -> FinetuningStrategy:
    return FinetuningStrategy(strategy_type=t, learning_rate=1e-3, **kw)


def trainable_names(model: nn.Module) -> set[str]:
    return {n for n, p in model.named_parameters() if p.requires_grad}


def forward_ok(model: nn.Module, size: int = 64) -> torch.Tensor:
    model.eval()
    x = torch.randn(2, 3, size, size, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, NUM_CLASSES)
    return out


def input_size(name: str) -> int:
    return 224 if ("swin" in name or "vit" in name or "deit" in name) else 64


@pytest.mark.parametrize("name", ALL)
def test_head_only_trains_exactly_the_head(name):
    model = make(name)
    heads = head_module_names(model)
    model, _ = apply_strategy(model, strat(FinetuningType.HEAD_ONLY))
    names = trainable_names(model)
    assert names, "head must be trainable"
    assert all(is_under(n, heads) for n in names), f"non-head params trainable: {sorted(names)[:5]}"
    # Regression: the old substring test unfroze ViT 'mlp.fc1/fc2'.
    assert not any(".mlp.fc" in n for n in names)


@pytest.mark.parametrize("name", ALL)
def test_full_finetuning_trains_everything(name):
    model, _ = apply_strategy(make(name), strat(FinetuningType.FULL_FINETUNING))
    assert all(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("name", ALL)
def test_bitfit_trains_biases_and_head_only(name):
    model = make(name)
    heads = head_module_names(model)
    model, _ = apply_strategy(model, strat(FinetuningType.BITFIT))
    for n in trainable_names(model):
        assert n.endswith(".bias") or is_under(n, heads), n


@pytest.mark.parametrize("name", ALL)
def test_lora_adapts_backbone_layers_and_keeps_head_trainable(name):
    model = make(name)
    model, state = apply_strategy(model, strat(FinetuningType.LORA, lora_rank=4, lora_alpha=8))
    names = trainable_names(model)
    lora = [n for n in names if "lora_" in n]
    assert lora, "no LoRA parameters were created"
    # Every trainable param is a LoRA factor or (a copy of) the head.
    non_lora = [n for n in names if "lora_" not in n]
    assert non_lora and all("modules_to_save" in n for n in non_lora), non_lora[:5]
    # Base weights stay frozen.
    assert not any(n.endswith("base_layer.weight") for n in names)
    forward_ok(model, input_size(name))


@pytest.mark.parametrize("name", TRANSFORMERS)
def test_adapter_starts_as_identity_on_transformers(name):
    base = make(name)
    ref = forward_ok(base, input_size(name))
    model, state = apply_strategy(make(name), strat(FinetuningType.ADAPTER, adapter_size=16))
    assert state.adapter_modules
    out = forward_ok(model, input_size(name))
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)
    heads = state.heads
    for n in trainable_names(model):
        assert is_under(n, heads) or ".down." in n or ".up." in n, n


@pytest.mark.parametrize("name", CNNS)
def test_adapter_refuses_pure_cnns(name):
    with pytest.raises(StrategyNotApplicableError):
        apply_strategy(make(name), strat(FinetuningType.ADAPTER))


@pytest.mark.parametrize("name", ALL)
def test_discriminative_lr_gives_head_full_lr_and_stem_the_least(name):
    model = make(name)
    s = strat(FinetuningType.DISCRIMINATIVE_LR, layer_lr_decay=0.8)
    model, _ = apply_strategy(model, s)
    groups = param_groups(model, s, base_lr=1e-3)
    lr_of = {}
    for g in groups:
        for p in g["params"]:
            lr_of[id(p)] = g["initial_lr"]
    params = dict(model.named_parameters())
    heads = head_module_names(model)
    head_lrs = [lr_of[id(p)] for n, p in params.items() if is_under(n, heads)]
    first_group = layer_groups(model)[0]
    stem_lrs = [lr_of[id(params[n])] for n in first_group]
    assert max(head_lrs) == pytest.approx(1e-3)
    assert max(stem_lrs) < min(head_lrs), "earlier layers must learn slower than the head"
    assert all(id(p) in lr_of for p in model.parameters()), "every parameter must be optimized"


@pytest.mark.parametrize("name", ALL)
def test_gradual_unfreezing_walks_from_head_to_stem(name):
    model = make(name)
    heads = head_module_names(model)
    model, state = apply_strategy(model, strat(FinetuningType.GRADUAL_UNFREEZING))
    groups = state.groups
    assert all(is_under(n, heads) or n in groups[-1] for n in trainable_names(model))
    newly = unfreeze_next_group(model, state)
    assert newly and set(newly) <= set(groups[-2])
    # The new parameters must reach the optimizer (the old code never added them).
    added = param_groups(model, strat(FinetuningType.GRADUAL_UNFREEZING), 1e-3, names=newly)
    assert sum(len(g["params"]) for g in added) == len(newly)
    while state.can_unfreeze:
        unfreeze_next_group(model, state)
    assert all(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("name", ["resnet18", "efficientnet_b0"])
def test_frozen_backbone_keeps_batchnorm_statistics_fixed(name):
    model, _ = apply_strategy(make(name), strat(FinetuningType.HEAD_ONLY))
    model.train()
    set_frozen_norm_eval(model)
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    assert bns and all(not m.training for m in bns)
    before = [m.running_mean.clone() for m in bns]
    model(torch.randn(4, 3, 64, 64))
    for b, m in zip(before, bns):
        torch.testing.assert_close(b, m.running_mean)
