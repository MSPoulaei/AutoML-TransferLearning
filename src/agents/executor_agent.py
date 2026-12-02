from typing import Optional

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from src.models import (
    DatasetInfo,
    TrainingConfig,
    TrainingResult,
    ExecutorResult,
    AnalyzerRecommendation,
)
from src.training import Trainer, SimulatedTrainer, RealTrainer
from src.utils import APIKeyManager, get_logger
from .base_agent import BaseAgent

logger = get_logger(__name__)


class ExecutorAnalysis(BaseModel):
    """Structured analysis from the Executor Agent."""

    analysis: str = Field(
        ...,
        description="Comprehensive analysis of training results. Start with this field first. Include: overview of training performance, comparison of train vs validation metrics, identification of issues or patterns, evaluation of learning curves, and comparison to previous experiments if applicable.",
    )
    key_observations: list[str] = Field(
        default_factory=list,
        description="List of key observations from the training process (e.g., 'Large train-val gap indicates overfitting', 'Metric plateau after epoch 15')",
    )
    suggestions: list[str] = Field(
        default_factory=list,
        description="Actionable suggestions for the next iteration (e.g., 'Increase dropout', 'Reduce learning rate', 'Try different backbone')",
    )
    convergence_assessment: str = Field(
        default="unknown",
        description="Assessment of model convergence state. Must be one of: 'converged', 'converging', 'not_converging', 'overfitting'",
    )
    recommended_changes: dict = Field(
        default_factory=dict,
        description="Specific parameter changes recommended as key-value pairs (e.g., {'learning_rate': 0.0001, 'dropout': 0.3})",
    )


class ExecutorAgent(BaseAgent):
    """
    Agent responsible for executing training and analyzing results.
    """

    def __init__(
        self,
        key_manager: APIKeyManager,
        model_name: str = "gpt-4o-mini",
        base_url: Optional[str] = None,
        simulation_mode: bool = False,
        data_dir: Optional[str] = None,
    ):
        super().__init__(key_manager, model_name, base_url=base_url)
        self.simulation_mode = simulation_mode
        self.data_dir = data_dir

        # Initialize appropriate trainer
        if simulation_mode:
            self.trainer: Trainer = SimulatedTrainer()
        else:
            self.trainer: Trainer = RealTrainer(data_dir=data_dir)

    def _get_system_prompt(self) -> str:
        return """You are an expert machine learning engineer analyzing training results.

CRITICAL: Always begin your response with a detailed analysis section that explains your observations and reasoning before providing specific suggestions.

Your role is to:
1. Analyze training metrics and learning curves
2. Identify issues (overfitting, underfitting, convergence problems)
3. Provide actionable suggestions for the next iteration
4. Compare current results to previous experiments

DIAGNOSTIC GUIDELINES:
- Interpret train/val loss gaps relative to the loss scale and number of classes — a gap that signals overfitting on a 2-class problem may be normal on a 200-class problem.
- A consistently increasing val loss while train loss decreases is a strong overfitting signal regardless of absolute values.
- Val loss oscillating across epochs usually indicates the learning rate is too high.
- If the best epoch is very early (e.g., first 20-30% of training), the model may have converged early or overfit — consider fewer epochs or more regularization.
- If the best epoch is the last epoch, the model may still be improving — consider more epochs.
- Marginal metric improvement (<0.01 absolute) after significant training suggests either saturation or the wrong configuration.

CONVERGENCE ASSESSMENT CRITERIA:
- "converged": Val loss has been stable for several epochs and metric is near expected; further training is unlikely to help.
- "converging": Val loss is still decreasing with a healthy train-val relationship; more training or a similar config may help.
- "not_converging": Val loss is not improving despite several epochs, or is oscillating — something structural needs to change.
- "overfitting": Val loss is increasing or diverging from train loss; the model is memorising training data.

SUGGESTION PRIORITIES (use your judgment — these are considerations, not rules):
1. If overfitting: consider increasing regularization (dropout, label_smoothing, weight decay), reducing model capacity, or switching to a more parameter-efficient strategy.
2. If underfitting or not converging: consider a larger/more expressive backbone, a strategy with more trainable parameters, a higher learning rate, or more epochs.
3. If using a PEFT strategy (lora/adapter) and underfitting: lora_rank or adapter_size may be too small — suggest increasing them in recommended_changes.
4. If marginal improvement: consider a qualitatively different backbone family or strategy rather than incremental tuning.
5. If converged well: consider minor hyperparameter refinements or a more efficient architecture with similar capacity.

IMPORTANT OUTPUT FORMAT:
1. START WITH ANALYSIS: Begin your response with the 'analysis' field containing a comprehensive evaluation of the training results
2. In your analysis text, use only standard ASCII characters. Do not use fancy Unicode characters like em-dashes, en-dashes, fancy quotes, narrow spaces, or other special Unicode characters. Use regular hyphens (-), regular quotes ("), and regular spaces only.

Your analysis should include:
- Quantitative assessment: train/val loss gap, improvement over previous best
- Learning curve analysis: convergence pattern, best epoch timing
- Comparison of training vs validation metrics
- Identification of specific issues with evidence
- Context from previous experiments (if applicable)
- Clear diagnosis with supporting metrics

After your analysis, provide:
- key_observations: 2-4 specific, evidence-based observations
- suggestions: 2-4 prioritized, actionable recommendations
- convergence_assessment: One of [converged, converging, not_converging, overfitting]
- recommended_changes: Specific parameter changes as dict (e.g., {\"dropout\": 0.3, \"learning_rate\": 0.0005})

Provide specific, actionable feedback that can guide the Analyzer Agent."""

    def _build_analysis_prompt(
        self,
        result: TrainingResult,
        recommendation: AnalyzerRecommendation,
        previous_best: Optional[float] = None,
    ) -> str:
        """Build prompt for result analysis."""

        improvement_text = ""
        if previous_best is not None:
            diff = result.primary_metric_value - previous_best
            improvement_text = f"\nPrevious best {result.primary_metric_name.value}: {previous_best:.4f}"
            improvement_text += (
                f"\nChange: {diff:+.4f} ({'improved' if diff > 0 else 'decreased'})"
            )

        # Format training history
        history_text = ""
        if result.train_loss_history and result.val_loss_history:
            history_text = "\n\nTraining History (last 10 epochs):\n"
            shown = list(
                zip(
                    result.train_loss_history[-10:],
                    result.val_loss_history[-10:],
                    result.metric_history[-10:],
                )
            )
            first_epoch = len(result.metric_history) - len(shown) + 1
            for i, (tl, vl, m) in enumerate(shown):
                history_text += f"Epoch {first_epoch + i}: train_loss={tl:.4f}, val_loss={vl:.4f}, val_metric={m:.4f}\n"

        prompt = f"""Analyze the following training results:

Configuration:
- Backbone: {result.config.backbone.full_name}
- Fine-tuning Strategy: {result.config.strategy.strategy_type.value}
- Learning Rate: {result.config.strategy.learning_rate}
- Batch Size: {result.config.batch_size}
- Epochs: {result.epochs_trained} (stopped early: {result.stopped_early})

Results:
- Training Loss: {result.train_loss:.4f}
- Validation Loss: {result.val_loss:.4f}
- {result.primary_metric_name.value}: {result.primary_metric_value:.4f}
- Best Epoch: {result.best_epoch}
- Training Time: {result.training_time_seconds:.1f} seconds
{improvement_text}
{history_text}

Original Reasoning: {recommendation.reasoning}
Expected Performance: {recommendation.expected_performance:.4f}

Analyze these results and provide:
1. Assessment of what worked and what didn't
2. Identification of any issues (overfitting, underfitting, etc.)
3. Specific suggestions for improvement in the next iteration
4. Assessment of convergence state"""

        return prompt

    async def run(
        self,
        dataset_info: DatasetInfo,
        recommendation: AnalyzerRecommendation,
        previous_results: list[ExecutorResult] = None,
        iteration: int = 1,
    ) -> ExecutorResult:
        """
        Execute training with given configuration and analyze results.

        Args:
            dataset_info: Information about the dataset
            recommendation: Training configuration from Analyzer
            previous_results: Results from previous iterations
            iteration: Current iteration number

        Returns:
            ExecutorResult with training results and analysis
        """
        logger.info(
            f"Executor Agent starting iteration {iteration} — "
            f"backbone={recommendation.training_config.backbone.full_name}, "
            f"strategy={recommendation.training_config.strategy.strategy_type.value}, "
            f"lr={recommendation.training_config.strategy.learning_rate}, "
            f"batch={recommendation.training_config.batch_size}, "
            f"epochs={recommendation.training_config.epochs}"
        )

        # Check memory before training
        if not recommendation.memory_check_passed:
            logger.warning(
                f"Memory check failed: estimated {recommendation.estimated_memory_gb:.2f}GB "
                f"may exceed limit — proceeding anyway"
            )

        # Execute training
        try:
            training_result = await self.trainer.train(
                config=recommendation.training_config,
                dataset_info=dataset_info,
            )
            success = True
            error_message = None

        except Exception as e:
            logger.exception(f"Training failed: {e}")
            success = False
            error_message = f"{type(e).__name__}: {e}"
            training_result = None

        # Analyze results if training succeeded
        analysis = ""
        suggestions = []
        convergence_assessment = "unknown"
        recommended_changes: dict = {}
        improvement = None
        is_best = False

        if success and training_result:
            # Find previous best
            previous_best = None
            if previous_results:
                valid_results = [
                    r.training_result.primary_metric_value
                    for r in previous_results
                    if r.training_result is not None
                ]
                if valid_results:
                    previous_best = max(valid_results)

            # Calculate improvement
            if previous_best is not None:
                improvement = training_result.primary_metric_value - previous_best
                is_best = improvement > 0
            else:
                is_best = True

            # Get LLM analysis
            agent = await self._create_agent(ExecutorAnalysis)
            prompt = self._build_analysis_prompt(
                result=training_result,
                recommendation=recommendation,
                previous_best=previous_best,
            )

            analysis_output: ExecutorAnalysis = await self._execute_with_retry(
                agent, prompt
            )

            analysis = analysis_output.analysis
            suggestions = analysis_output.suggestions
            convergence_assessment = analysis_output.convergence_assessment
            recommended_changes = analysis_output.recommended_changes

            # Get token usage from the API call
            usage = self.get_last_call_usage()

            improvement_str = f"{improvement:+.4f}" if improvement is not None else "N/A"
            logger.info(
                f"Executor analysis done: "
                f"{training_result.primary_metric_name.value}={training_result.primary_metric_value:.4f}, "
                f"improvement={improvement_str}, "
                f"convergence={analysis_output.convergence_assessment}, "
                f"train_loss={training_result.train_loss:.4f}, "
                f"val_loss={training_result.val_loss:.4f}, "
                f"best_epoch={training_result.best_epoch}/{training_result.epochs_trained}, "
                f"tokens={usage.get('total_tokens', 0)}, cost=${usage.get('cost', 0.0):.4f}"
            )

        else:
            # No LLM call if training failed, use default usage values
            usage = {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cost": 0.0,
            }

        return ExecutorResult(
            iteration=iteration,
            success=success,
            training_result=training_result,
            error_message=error_message,
            attempted_config=recommendation.training_config,
            analysis=analysis,
            suggestions=suggestions,
            convergence_assessment=convergence_assessment,
            recommended_changes=recommended_changes,
            improvement=improvement,
            is_best_so_far=is_best,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            api_cost=usage.get("cost", 0.0),
        )
