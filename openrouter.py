"""
openrouter.py

Thin async wrapper around the OpenRouter chat completions API.

Provides:
- query_model(model, messages, ...)
- query_models_parallel(models, messages, ...)

You can adapt this to any HTTP LLM provider by changing BASE_URL and payload.
"""

import os
import asyncio
from typing import List, Dict, Optional, Any
import aiohttp


BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"

# Optional: identify your app
DEFAULT_REFERER = "http://localhost"
DEFAULT_TITLE = "Zonal Brain Council"


class OpenRouterError(Exception):
    pass


async def _post_chat_completion(
    session: aiohttp.ClientSession,
    model: str,
    messages: List[Dict[str, str]],
    timeout: Optional[float] = 30.0,
    **extra_params: Any,
) -> Optional[Dict[str, Any]]:
    """
    Low-level POST to OpenRouter chat completions.

    Returns a dict with:
        {
          "model": model_name,
          "content": str   # assistant content
        }
    or None if the call fails.
    """
    api_key = os.getenv(OPENROUTER_API_KEY_ENV)
    if not api_key:
        raise OpenRouterError(
            f"{OPENROUTER_API_KEY_ENV} environment variable is not set."
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": DEFAULT_REFERER,
        "X-Title": DEFAULT_TITLE,
    }

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    # allow caller to pass max_tokens, temperature, etc.
    payload.update(extra_params)

    try:
        async with session.post(
            BASE_URL,
            json=payload,
            headers=headers,
            timeout=timeout,
        ) as resp:
            if resp.status != 200:
                text = await resp.text()
                raise OpenRouterError(
                    f"OpenRouter returned status {resp.status}: {text}"
                )

            data = await resp.json()
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        # Network or timeout error – return None, caller handles fallback
        return None

    # OpenRouter-style response: choices[0].message.content
    try:
        choices = data.get("choices", [])
        if not choices:
            return None
        msg = choices[0].get("message", {})
        content = msg.get("content", "")
        return {"model": model, "content": content}
    except Exception:
        return None


async def query_model(
    model: str,
    messages: List[Dict[str, str]],
    timeout: Optional[float] = 30.0,
    **extra_params: Any,
) -> Optional[Dict[str, Any]]:
    """
    Query a single model.

    Args:
        model: model identifier (e.g. "openai/gpt-4.1-mini", "google/gemini-2.5-flash").
        messages: OpenAI-style chat messages.
        timeout: request timeout in seconds.
        extra_params: extra JSON parameters like max_tokens, temperature, etc.

    Returns:
        {"model": model, "content": str} or None on failure.
    """
    async with aiohttp.ClientSession() as session:
        return await _post_chat_completion(session, model, messages, timeout, **extra_params)


async def query_models_parallel(
    models: List[str],
    messages: List[Dict[str, str]],
    timeout: Optional[float] = 30.0,
    **extra_params: Any,
) -> Dict[str, Optional[Dict[str, Any]]]:
    """
    Query multiple models in parallel with the SAME message list.

    Args:
        models: list of model names.
        messages: chat messages.
        timeout: request timeout.
        extra_params: extra JSON params passed to all calls.

    Returns:
        Dict model_name -> {"model": model_name, "content": str} or None on failure.
    """
    async with aiohttp.ClientSession() as session:
        tasks = []
        for m in models:
            tasks.append(
                _post_chat_completion(
                    session,
                    m,
                    messages,
                    timeout,
                    **extra_params,
                )
            )
        results = await asyncio.gather(*tasks, return_exceptions=True)

    out: Dict[str, Optional[Dict[str, Any]]] = {}
    for model, result in zip(models, results):
        if isinstance(result, Exception):
            out[model] = None
        else:
            out[model] = result
    return out
