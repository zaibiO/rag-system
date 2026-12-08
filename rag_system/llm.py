"""The single place this project calls an LLM: OpenRouter's OpenAI-compatible API.

Defaults to free models. Override with OPENROUTER_MODEL / OPENROUTER_FALLBACK_MODELS.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"
# OpenRouter tries these in order when the main model is rate-limited or down.
DEFAULT_FALLBACKS = ("google/gemma-4-31b-it:free", "nvidia/nemotron-3-ultra-550b-a55b:free")

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


def model_settings() -> tuple[str, list[str]]:
    model = os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL)
    env_fallbacks = os.environ.get("OPENROUTER_FALLBACK_MODELS")
    fallbacks = env_fallbacks.split(",") if env_fallbacks is not None else list(DEFAULT_FALLBACKS)
    return model, [m.strip() for m in fallbacks if m.strip() and m.strip() != model]


def make_client(app_name: str = "rag-system") -> Any:
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key from https://openrouter.ai/keys")
    # The SDK retries 429s and 5xx with backoff, which matters on free-tier rate limits.
    return OpenAI(base_url=OPENROUTER_BASE_URL, api_key=key, max_retries=4, default_headers={"X-Title": app_name})


def chat(client: Any, *, messages: list[dict], model: str | None = None, max_tokens: int = 4096, **extra: Any) -> Any:
    primary, fallbacks = model_settings()
    model = model or primary
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0,
        extra_body={"models": [model, *fallbacks]} if fallbacks else None,
        **extra,
    )
    # Free providers occasionally answer 200 with an error body and no choices.
    if not getattr(response, "choices", None):
        raise LLMError(f"Provider returned no choices: {getattr(response, 'model_extra', None) or response}")
    return response


def extract_json(text: str) -> str:
    """Pull the JSON object out of a reply that may wrap it in prose or a code fence."""
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in the reply")
    return text[start : end + 1]


def structured_call(
    client: Any,
    *,
    system: str,
    prompt: str,
    schema: type[T],
    model: str | None = None,
    max_tokens: int = 4096,
) -> T:
    """Ask for JSON matching ``schema``, validate it, and give the model one chance to repair it.

    Free models differ in how well they support native structured outputs, so the
    schema goes in the prompt and validation happens here, for every model alike.
    """
    schema_json = json.dumps(schema.model_json_schema())
    messages: list[dict] = [
        {"role": "system", "content": f"{system}\n\nReply with only a JSON object that matches this JSON Schema, and no other text:\n{schema_json}"},
        {"role": "user", "content": prompt},
    ]
    for attempt in (1, 2):
        response = chat(client, messages=messages, model=model, max_tokens=max_tokens, response_format={"type": "json_object"})
        text = response.choices[0].message.content or ""
        try:
            return schema.model_validate_json(extract_json(text))
        except (ValueError, ValidationError) as exc:
            if attempt == 2:
                raise LLMError(f"Model did not return valid {schema.__name__} JSON: {exc}") from exc
            messages += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": f"That reply was not valid: {exc}. Reply again with only the corrected JSON object."},
            ]
    raise AssertionError("unreachable")
