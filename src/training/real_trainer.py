"""Async adapter that exposes :class:`TrialRunner` through the ``Trainer`` interface."""

import asyncio
import gc
from typing import Optional

import torch

from src.models import DatasetInfo, TrainingConfig, TrainingResult
from src.utils import get_logger

from .trainer import Trainer
from .trial_runner import TrialRunner

logger = get_logger(__name__)


class RealTrainer(Trainer):
    """Runs real PyTorch training in a worker thread so the event loop stays responsive."""

    def __init__(
        self,
        data_dir: Optional[str] = None,
        device: Optional[str] = None,
        num_workers: int = 4,
        output_dir: Optional[str] = None,
        save_checkpoints: bool = False,
    ):
        self.runner = TrialRunner(
            data_dir=data_dir,
            device=device,
            num_workers=num_workers,
            output_dir=output_dir,
            save_checkpoints=save_checkpoints,
        )
        self._trial_counter = 0

    @property
    def device(self) -> torch.device:
        return self.runner.device

    async def train(self, config: TrainingConfig, dataset_info: DatasetInfo) -> TrainingResult:
        self._trial_counter += 1
        trial_id = f"trial_{self._trial_counter:03d}_{config.backbone.variant}_{config.strategy.strategy_type.value}"
        return await asyncio.to_thread(self.runner.run, config, dataset_info, trial_id)

    def cleanup(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
