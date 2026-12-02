"""The analyzer -> executor -> orchestrator loop, run end to end with a scripted LLM.

pydantic-ai's ``TestModel`` stands in for the LLM, so this needs no API key
and no network access.
"""

import pytest
from pydantic_ai.models.test import TestModel

import src.training.trial_runner as trial_runner
from src.models import DatasetDomain, DatasetInfo
from src.orchestrator import Orchestrator

from .conftest import CLASSES


def _analyzer_says(strategy: str, variant: str = "resnet18", family: str = "resnet") -> TestModel:
    return TestModel(
        custom_output_args={
            "reasoning": "scripted",
            "backbone_family": family,
            "backbone_variant": variant,
            "finetuning_strategy": strategy,
            "learning_rate": 3e-3,
            "batch_size": 16,
            "epochs": 1,
            "dropout": 0.6,  # > 0.5 used to crash the LoRA config for every strategy
            "label_smoothing": 0.0,
            "expected_performance": 0.5,
            "confidence": 0.5,
        }
    )


@pytest.fixture
def no_downloads(monkeypatch):
    original = trial_runner._create_backbone

    def offline(config, num_classes):
        return original(config.model_copy(update={"backbone": config.backbone.model_copy(update={"pretrained": False})}), num_classes)

    monkeypatch.setattr(trial_runner, "_create_backbone", offline)


def _orchestrator(tmp_path, data_dir, strategy, **kw):
    orch = Orchestrator(
        api_keys=["test-key"],
        model_name="test",
        data_dir=str(data_dir),
        checkpoint_dir=str(tmp_path / "ckpt"),
        database_url=f"sqlite:///{tmp_path / 'exp.db'}",
    )
    orch.analyzer.model_override = _analyzer_says(strategy, **kw)
    orch.executor.model_override = TestModel()
    orch.executor.trainer.runner.num_workers = 0
    orch.executor.trainer.runner.device = trial_runner.pick_device("cpu")
    return orch


def _info():
    return DatasetInfo(
        num_classes=CLASSES,
        num_samples=96,
        image_size=(32, 32),
        domain=DatasetDomain.OTHER,
        domain_description="synthetic colour blobs",
    )


@pytest.mark.slow
async def test_loop_trains_at_model_resolution_and_records_results(tmp_path, split_folder, no_downloads):
    orch = _orchestrator(tmp_path, split_folder, "head_only")
    state = await orch.run(_info(), budget=1, early_stopping_patience=5)
    assert state.status == "completed"
    rec = state.experiment_history[0]
    assert rec.result.success, rec.result.error_message
    tr = rec.result.training_result
    # The backbone runs at its pretrained resolution, not the 32px of the raw images.
    assert tr.config.backbone.input_size == (224, 224)
    assert tr.test_metrics and 0.0 <= tr.primary_metric_value <= 1.0


@pytest.mark.slow
async def test_failed_trial_is_recorded_and_shown_to_the_analyzer(tmp_path, split_folder, no_downloads):
    # Adapters on a pure CNN must fail loudly, not quietly train something else.
    orch = _orchestrator(tmp_path, split_folder, "adapter")
    state = await orch.run(_info(), budget=1, early_stopping_patience=5)
    res = state.experiment_history[0].result
    assert not res.success and "StrategyNotApplicableError" in res.error_message
    assert res.attempted_config is not None
    assert state.status == "failed"

    from src.agents.analyzer_agent import AnalyzerContext

    prompt = orch.analyzer._build_prompt(
        AnalyzerContext(dataset_info=_info(), memory_limit_mb=1e4, previous_results=[res], iteration=2, total_budget=2)
    )
    assert "FAILED" in prompt and "adapter" in prompt
