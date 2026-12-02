# src/utils/pricing.py
"""
OpenAI API pricing constants for token usage and cost tracking.

Updated: January 2026
Source: https://openai.com/pricing
"""

import json
import logging
import os
from typing import Dict, Optional


# Pricing per 1M tokens (in USD)
OPENAI_PRICING: Dict[str, Dict[str, float]] = {
    # GPT-4o models
    "gpt-4o": {
        "input": 2.50,  # $2.50 per 1M input tokens
        "output": 10.00,  # $10.00 per 1M output tokens
    },
    "gpt-4o-2024-11-20": {
        "input": 2.50,
        "output": 10.00,
    },
    "gpt-4o-2024-08-06": {
        "input": 2.50,
        "output": 10.00,
    },
    "gpt-4o-2024-05-13": {
        "input": 5.00,
        "output": 15.00,
    },
    "gpt-4o-mini": {
        "input": 0.15,  # $0.15 per 1M input tokens
        "output": 0.60,  # $0.60 per 1M output tokens
    },
    "gpt-4o-mini-2024-07-18": {
        "input": 0.15,
        "output": 0.60,
    },
    # GPT-4 Turbo models
    "gpt-4-turbo": {
        "input": 10.00,
        "output": 30.00,
    },
    "gpt-4-turbo-2024-04-09": {
        "input": 10.00,
        "output": 30.00,
    },
    "gpt-4-turbo-preview": {
        "input": 10.00,
        "output": 30.00,
    },
    # GPT-4 models
    "gpt-4": {
        "input": 30.00,
        "output": 60.00,
    },
    "gpt-4-0613": {
        "input": 30.00,
        "output": 60.00,
    },
    "gpt-4-32k": {
        "input": 60.00,
        "output": 120.00,
    },
    # GPT-3.5 Turbo models
    "gpt-3.5-turbo": {
        "input": 0.50,
        "output": 1.50,
    },
    "gpt-3.5-turbo-0125": {
        "input": 0.50,
        "output": 1.50,
    },
    "gpt-3.5-turbo-1106": {
        "input": 1.00,
        "output": 2.00,
    },
}


_warned_unpriced: set[str] = set()


def _env_pricing() -> Dict[str, Dict[str, float]]:
    """Prices from ``LLM_PRICING_JSON``, e.g. ``{"openai/gpt-oss-20b": {"input": 0.1, "output": 0.5}}``.

    Use this for non-OpenAI models (Groq, OpenRouter, local) so their cost is
    reported correctly; prices are USD per 1M tokens.
    """
    raw = os.environ.get("LLM_PRICING_JSON")
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return {k: {"input": float(v["input"]), "output": float(v["output"])} for k, v in data.items()}
    except (ValueError, KeyError, TypeError):
        return {}


def get_model_pricing(model_name: str) -> Optional[Dict[str, float]]:
    """Price per 1M tokens for ``model_name``, or ``None`` if unknown.

    Unknown models are *not* priced as gpt-4o any more: that overstated the
    cost of small open models by orders of magnitude.
    """
    table = {**OPENAI_PRICING, **_env_pricing()}
    if model_name in table:
        return table[model_name]
    base_key = "-".join(model_name.split("-")[0:2])
    if base_key in OPENAI_PRICING and base_key != model_name:
        return OPENAI_PRICING[base_key]
    return None


def is_priced(model_name: str) -> bool:
    return get_model_pricing(model_name) is not None


def calculate_cost(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """
    Calculate the cost of an API call based on token usage.

    Args:
        model_name: Name of the OpenAI model
        input_tokens: Number of input tokens used
        output_tokens: Number of output tokens generated

    Returns:
        Cost in USD
    """
    pricing = get_model_pricing(model_name)
    if pricing is None:
        if model_name not in _warned_unpriced:
            _warned_unpriced.add(model_name)
            logging.getLogger(__name__).warning(
                f"No price known for model '{model_name}'; reporting $0. "
                "Set LLM_PRICING_JSON to price it. Token counts are still tracked."
            )
        return 0.0

    # Pricing is per 1M tokens, so divide by 1,000,000
    input_cost = (input_tokens / 1_000_000) * pricing["input"]
    output_cost = (output_tokens / 1_000_000) * pricing["output"]

    return input_cost + output_cost


def format_cost(cost: float) -> str:
    """
    Format cost for display.

    Args:
        cost: Cost in USD

    Returns:
        Formatted string (e.g., "$0.0123" or "$1.23")
    """
    if cost < 0.01:
        return f"${cost:.4f}"
    elif cost < 1.0:
        return f"${cost:.3f}"
    else:
        return f"${cost:.2f}"


def get_all_models() -> list[str]:
    """
    Get list of all supported model names.

    Returns:
        List of model names
    """
    return list(OPENAI_PRICING.keys())


# Token limits for different models (context window sizes)
MODEL_TOKEN_LIMITS: Dict[str, int] = {
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4-turbo": 128_000,
    "gpt-4": 8_192,
    "gpt-4-32k": 32_768,
    "gpt-3.5-turbo": 16_385,
}


def get_token_limit(model_name: str) -> int:
    """
    Get the token limit (context window) for a model.

    Args:
        model_name: Name of the OpenAI model

    Returns:
        Maximum number of tokens (context window size)
    """
    # Try exact match
    if model_name in MODEL_TOKEN_LIMITS:
        return MODEL_TOKEN_LIMITS[model_name]

    # Try base model
    base_model = model_name.split("-")[0:2]
    base_key = "-".join(base_model)

    if base_key in MODEL_TOKEN_LIMITS:
        return MODEL_TOKEN_LIMITS[base_key]

    # Default to 128k for newer models
    return 128_000
