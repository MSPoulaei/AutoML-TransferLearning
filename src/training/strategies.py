"""Fine-tuning strategies for timm image classifiers.

Every strategy decides which parameters train and how the optimizer groups
them. Module names come from timm's own metadata, never from substring
guesses:

* the classification head is ``model.pretrained_cfg["classifier"]``
  (``fc``, ``head``, ``head.fc``, ``classifier`` ...);
* layer depth comes from ``model.group_matcher()``, ordered stem -> head.

A strategy that cannot be applied to a model raises
:class:`StrategyNotApplicableError`. It never silently falls back to a
different strategy, because the result would be logged under the wrong name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch.nn as nn
from timm.models import group_parameters
from timm.optim import param_groups_layer_decay

from src.models import FinetuningStrategy, FinetuningType
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

try:
    from peft import LoraConfig, get_peft_model

    PEFT_AVAILABLE = True
except ImportError:  # pragma: no cover - peft is a hard dependency in pyproject
    PEFT_AVAILABLE = False


class StrategyNotApplicableError(ValueError):
    """The requested strategy does not fit this backbone (e.g. adapters on a pure CNN)."""


# ----------------------------------------------------------------------------
# Model introspection
# ----------------------------------------------------------------------------


def head_module_names(model: nn.Module) -> list[str]:
    """Names of the classification-head modules of a timm model."""
    cfg = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", {}) or {}
    clf = cfg.get("classifier")
    names = [clf] if isinstance(clf, str) else list(clf or [])
    modules = dict(model.named_modules())
    names = [n for n in names if n in modules]
    if not names and hasattr(model, "get_classifier"):
        target = model.get_classifier()
        names = [n for n, m in modules.items() if m is target and n]
    if not names:
        raise StrategyNotApplicableError(f"Cannot locate classification head of {type(model).__name__}")
    return names


def is_under(name: str, prefixes: list[str]) -> bool:
    """True if ``name`` is one of ``prefixes`` or nested below one of them."""
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def layer_groups(model: nn.Module) -> list[list[str]]:
    """Parameter names grouped by depth, ordered stem -> head (timm coarse groups)."""
    grouped = group_parameters(model, model.group_matcher(coarse=True))
    return [list(grouped[k]) for k in sorted(grouped)]


def _freeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = False


def _unfreeze(model: nn.Module, prefixes: list[str]) -> None:
    for name, p in model.named_parameters():
        if is_under(name, prefixes):
            p.requires_grad = True


def count_params(model: nn.Module) -> tuple[int, int]:
    """(trainable, total) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def set_frozen_norm_eval(model: nn.Module, force: bool = False) -> None:
    """Put BatchNorm layers whose parameters are all frozen into eval mode.

    Call after every ``model.train()``. A frozen backbone must not keep
    updating its running statistics, otherwise "head only" is not a linear
    probe. ``force=True`` freezes all BatchNorm statistics (the ``freeze_bn`` option).
    """
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            params = list(m.parameters(recurse=False))
            if force or (params and not any(p.requires_grad for p in params)):
                m.eval()


# ----------------------------------------------------------------------------
# Adapters (AdaptFormer-style parallel adapters on transformer MLPs)
# ----------------------------------------------------------------------------


class ParallelAdapterMlp(nn.Module):
    """``mlp(x) + s * up(act(down(x)))``. The up-projection starts at zero, so at step 0 the model is unchanged."""

    def __init__(self, mlp: nn.Module, dim: int, bottleneck: int, scale: float = 0.1, dropout: float = 0.0):
        super().__init__()
        self.mlp = mlp
        self.down = nn.Linear(dim, bottleneck)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck, dim)
        self.scale = scale
        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return self.mlp(x) + self.scale * self.up(self.drop(self.act(self.down(x))))


def _transformer_mlps(model: nn.Module, heads: list[str]) -> list[tuple[str, nn.Module, int]]:
    """MLP blocks that act on the last dimension (ViT, DeiT, Swin, ConvNeXt, EVA, ...)."""
    found = []
    for name, m in model.named_modules():
        if is_under(name, heads) or not name.endswith("mlp"):
            continue
        fc1, fc2 = getattr(m, "fc1", None), getattr(m, "fc2", None)
        if isinstance(fc1, nn.Linear) and isinstance(fc2, nn.Linear) and fc1.in_features == fc2.out_features:
            found.append((name, m, fc1.in_features))
    return found


def _set_submodule(model: nn.Module, name: str, new: nn.Module) -> None:
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child, new)


# ----------------------------------------------------------------------------
# Strategy application
# ----------------------------------------------------------------------------


@dataclass
class StrategyState:
    """What a strategy did to the model; the trainer uses it to build and extend the optimizer."""

    strategy: FinetuningType
    heads: list[str]
    lora_targets: list[str] = field(default_factory=list)
    adapter_modules: list[str] = field(default_factory=list)
    # Gradual unfreezing: parameter-name groups ordered stem -> head, and how many
    # groups (counted from the head) are currently trainable.
    groups: list[list[str]] = field(default_factory=list)
    unfrozen_groups: int = 0

    @property
    def can_unfreeze(self) -> bool:
        return self.strategy == FinetuningType.GRADUAL_UNFREEZING and self.unfrozen_groups < len(self.groups)


def lora_target_modules(model: nn.Module, heads: list[str]) -> list[str]:
    """Linear layers outside the head; for CNNs without them, dense (groups == 1) convolutions."""
    linear = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and not is_under(n, heads)]
    if linear:
        return linear
    return [
        n
        for n, m in model.named_modules()
        if isinstance(m, nn.Conv2d) and m.groups == 1 and not is_under(n, heads)
    ]


def apply_strategy(
    model: nn.Module, strategy: FinetuningStrategy, dropout: float = 0.0
) -> tuple[nn.Module, StrategyState]:
    """Configure ``model`` for ``strategy``. Returns the model (possibly wrapped) and its state."""
    st = strategy.strategy_type
    heads = head_module_names(model)
    state = StrategyState(strategy=st, heads=heads)

    if st == FinetuningType.FULL_FINETUNING or st == FinetuningType.DISCRIMINATIVE_LR:
        for p in model.parameters():
            p.requires_grad = True

    elif st == FinetuningType.HEAD_ONLY:
        _freeze_all(model)
        _unfreeze(model, heads)

    elif st == FinetuningType.BITFIT:
        _freeze_all(model)
        for name, p in model.named_parameters():
            if name.endswith(".bias"):
                p.requires_grad = True
        _unfreeze(model, heads)

    elif st == FinetuningType.GRADUAL_UNFREEZING:
        # Stage 0 trains the whole last coarse group: the head plus whatever timm
        # groups with it (final norm, conv_head). Later stages walk towards the stem.
        state.groups = layer_groups(model)
        _freeze_all(model)
        _unfreeze(model, heads + state.groups[-1])
        state.unfrozen_groups = 1

    elif st == FinetuningType.LORA:
        if not PEFT_AVAILABLE:
            raise StrategyNotApplicableError("peft is not installed")
        targets = lora_target_modules(model, heads)
        if not targets:
            raise StrategyNotApplicableError(f"No LoRA-compatible layers in {type(model).__name__}")
        cfg = LoraConfig(
            r=strategy.lora_rank,
            lora_alpha=strategy.lora_alpha,
            lora_dropout=strategy.lora_dropout,
            target_modules=targets,
            modules_to_save=heads,
            bias="none",
        )
        model = get_peft_model(model, cfg)
        n_lora = sum(1 for _, m in model.named_modules() if hasattr(m, "lora_A") and len(m.lora_A) > 0)
        if n_lora == 0:
            raise StrategyNotApplicableError("LoRA config matched no modules")
        state.lora_targets = targets

    elif st == FinetuningType.ADAPTER:
        mlps = _transformer_mlps(model, heads)
        if not mlps:
            raise StrategyNotApplicableError(
                f"Adapters need transformer-style MLP blocks; {type(model).__name__} has none"
            )
        _freeze_all(model)
        for name, mlp, dim in mlps:
            _set_submodule(model, name, ParallelAdapterMlp(mlp, dim, strategy.adapter_size, dropout=dropout))
            state.adapter_modules.append(name)
        _unfreeze(model, heads)

    else:  # pragma: no cover - exhaustive over FinetuningType
        raise StrategyNotApplicableError(f"Unknown strategy {st}")

    trainable, total = count_params(model)
    if trainable == 0:
        raise StrategyNotApplicableError(f"{st.value} left no trainable parameters")
    logger.info(f"Strategy {st.value}: {trainable:,}/{total:,} trainable ({100 * trainable / total:.2f}%)")
    return model, state


def unfreeze_next_group(model: nn.Module, state: StrategyState) -> list[str]:
    """Gradual unfreezing step: unfreeze the next group below those already trainable.

    Returns the names of the newly trainable parameters, so the trainer can add
    them to the optimizer. Returns an empty list when everything is already trainable.
    """
    if not state.can_unfreeze:
        return []
    group = state.groups[len(state.groups) - 1 - state.unfrozen_groups]
    state.unfrozen_groups += 1
    params = dict(model.named_parameters())
    newly = [n for n in group if not params[n].requires_grad]
    for n in newly:
        params[n].requires_grad = True
    logger.info(f"Gradual unfreezing: {state.unfrozen_groups}/{len(state.groups)} groups trainable")
    return newly


# ----------------------------------------------------------------------------
# Optimizer parameter groups
# ----------------------------------------------------------------------------


def _no_decay(name: str, p) -> bool:
    return p.ndim <= 1 or name.endswith(".bias")


def param_groups(
    model: nn.Module,
    strategy: FinetuningStrategy,
    base_lr: float,
    names: Optional[list[str]] = None,
) -> list[dict]:
    """Optimizer param groups for the trainable parameters (or only ``names``).

    Every group carries ``initial_lr`` so the trainer's schedule can rescale it.
    Biases and 1-D parameters (norms) get no weight decay. For
    ``discriminative_lr`` the LR is scaled by ``layer_lr_decay ** depth`` with
    depth counted from the head, so the head gets ``base_lr`` and the stem
    gets the smallest LR.
    """
    wd = strategy.weight_decay
    if strategy.strategy_type == FinetuningType.DISCRIMINATIVE_LR and names is None:
        decay = strategy.layer_lr_decay or 0.75
        groups = param_groups_layer_decay(model, weight_decay=wd, layer_decay=decay)
        for g in groups:
            g["initial_lr"] = base_lr * g.pop("lr_scale", 1.0)
            g["lr"] = g["initial_lr"]
        return [g for g in groups if g["params"]]

    selected = [
        (n, p)
        for n, p in model.named_parameters()
        if p.requires_grad and (names is None or n in set(names))
    ]
    decay_p = [p for n, p in selected if not _no_decay(n, p)]
    no_decay_p = [p for n, p in selected if _no_decay(n, p)]
    out = []
    if decay_p:
        out.append({"params": decay_p, "weight_decay": wd, "lr": base_lr, "initial_lr": base_lr})
    if no_decay_p:
        out.append({"params": no_decay_p, "weight_decay": 0.0, "lr": base_lr, "initial_lr": base_lr})
    return out
