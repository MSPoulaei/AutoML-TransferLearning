"""Shared LLM plumbing for the agents.

Each agent gets its own OpenAI-compatible provider (base URL + API key), so
two agents can talk to different endpoints in one process. The old code set
``OPENAI_API_KEY``/``OPENAI_BASE_URL`` process-wide, which made agents
overwrite each other's settings. Temperature and seed are passed to the model
through ``ModelSettings``.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError, ModelRateLimitError
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from src.utils import APIKeyManager, calculate_cost, get_logger

logger = get_logger(__name__)

DEFAULT_BASE_URL = "https://api.openai.com/v1"


def _is_rate_limit(exc: Exception) -> bool:
    return isinstance(exc, ModelRateLimitError) or (
        isinstance(exc, ModelHTTPError) and exc.status_code == 429
    )


class BaseAgent(ABC):
    """Base class for all agents: provider setup, retries with key rotation, usage accounting."""

    def __init__(
        self,
        key_manager: APIKeyManager,
        model_name: str = "gpt-4o",
        base_url: Optional[str] = None,
        temperature: float = 0.7,
        max_retries: int = 3,
        seed: Optional[int] = None,
        model_override: Optional[Model] = None,
    ):
        """``model_override`` injects a ready model (e.g. pydantic-ai ``TestModel`` in tests)."""
        self.key_manager = key_manager
        self.model_name = model_name
        self.base_url = base_url or DEFAULT_BASE_URL
        self.temperature = temperature
        self.max_retries = max_retries
        self.seed = seed
        self.model_override = model_override

        self._agents: dict[tuple, Agent] = {}
        self._current_key: Optional[str] = None
        self._current_result_type: Optional[type] = None
        self._call_count = 0

        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_cost = 0.0
        self._last_call_tokens: Dict[str, Any] = {}

    @abstractmethod
    def _get_system_prompt(self) -> str:
        """The agent's system prompt."""

    @abstractmethod
    async def run(self, *args, **kwargs) -> Any:
        """Run the agent with given inputs."""

    # ------------------------------------------------------------------ setup

    def _model_settings(self) -> ModelSettings:
        settings: ModelSettings = {"temperature": self.temperature}
        if self.seed is not None:
            settings["seed"] = self.seed
        return settings

    def _build_model(self, api_key: str) -> Model:
        if self.model_override is not None:
            return self.model_override
        provider = OpenAIProvider(base_url=self.base_url, api_key=api_key)
        return OpenAIChatModel(self.model_name, provider=provider)

    async def _create_agent(self, result_type: type) -> Agent:
        """Agent for ``result_type`` bound to the next API key (cached per key)."""
        self._current_key = await self.key_manager.get_key()
        self._current_result_type = result_type
        cache_key = (result_type, self._current_key)
        agent = self._agents.get(cache_key)
        if agent is None:
            agent = Agent(
                self._build_model(self._current_key),
                output_type=result_type,
                instructions=self._get_system_prompt(),
                name=self.__class__.__name__,
                retries=self.max_retries,
                model_settings=self._model_settings(),
            )
            self._agents[cache_key] = agent
        return agent

    # -------------------------------------------------------------- execution

    async def _execute_with_retry(self, agent: Agent, prompt: str, deps: Any = None) -> Any:
        """Run ``agent``. On rate limits or API errors, rotate to another key and retry."""
        last_exception: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                self._call_count += 1
                result = await (agent.run(prompt, deps=deps) if deps is not None else agent.run(prompt))
                self._extract_token_usage(result)
                await self.key_manager.report_success(self._current_key)
                return result.output
            except Exception as e:  # noqa: BLE001 - classified below
                last_exception = e
                if _is_rate_limit(e):
                    retry_after = getattr(e, "retry_after", None)
                    logger.warning(f"{self.__class__.__name__}: rate limited (attempt {attempt}), rotating key")
                    await self.key_manager.report_rate_limit(
                        self._current_key, int(retry_after) if retry_after else None
                    )
                else:
                    logger.error(f"{self.__class__.__name__}: attempt {attempt} failed: {type(e).__name__}: {e}")
                    await self.key_manager.report_error(self._current_key, e)
                if attempt < self.max_retries:
                    agent = await self._create_agent(self._current_result_type)
        raise last_exception or RuntimeError("Agent execution failed")

    # ------------------------------------------------------------------ usage

    def _extract_token_usage(self, result) -> None:
        usage = result.usage() if callable(getattr(result, "usage", None)) else None
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        output_tokens = getattr(usage, "output_tokens", 0) or 0
        call_cost = calculate_cost(self.model_name, input_tokens, output_tokens)
        self._total_input_tokens += input_tokens
        self._total_output_tokens += output_tokens
        self._total_cost += call_cost
        self._last_call_tokens = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "cost": call_cost,
        }

    @property
    def call_count(self) -> int:
        return self._call_count

    @property
    def total_tokens(self) -> int:
        return self._total_input_tokens + self._total_output_tokens

    @property
    def total_cost(self) -> float:
        return self._total_cost

    def get_last_call_usage(self) -> Dict[str, Any]:
        return self._last_call_tokens.copy()

    def reset_usage_tracking(self) -> None:
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_cost = 0.0
        self._last_call_tokens = {}
