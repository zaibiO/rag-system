"""The single place this project calls Claude, through the official Anthropic SDK."""

from __future__ import annotations

import os
from typing import Any, TypeVar

import anthropic
from pydantic import BaseModel

DEFAULT_MODEL = os.environ.get("RAG_MODEL", "claude-opus-5-5")
# If a safety classifier declines a request, the API re-runs it on a fallback
# model inside the same call instead of returning a refusal.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


def make_client() -> anthropic.Anthropic:
    # Reads ANTHROPIC_API_KEY (or another configured credential) from the environment.
    return anthropic.Anthropic()


def structured_call(
    client: Any,
    *,
    system: str,
    prompt: str,
    schema: type[T],
    model: str = DEFAULT_MODEL,
    effort: str = "medium",
    max_tokens: int = 16000,
) -> T:
    """One request whose reply is validated against a Pydantic model."""
    response = client.beta.messages.parse(
        model=model,
        max_tokens=max_tokens,
        betas=[FALLBACK_BETA],
        fallbacks="default",
        output_config={"effort": effort},
        output_format=schema,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "refusal":
        raise LLMError(f"Request was declined: {response.stop_details}")
    if response.stop_reason == "max_tokens":
        raise LLMError("Response hit max_tokens before the JSON was complete")
    if response.parsed_output is None:
        raise LLMError("Response did not contain parseable structured output")
    return response.parsed_output
