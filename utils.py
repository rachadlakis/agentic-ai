"""
LLM caller using raw HTTP requests (httpx).
Supports: OpenAI, Anthropic, Google Gemini
"""

import os
import httpx
from dotenv import load_dotenv
from typing import Any

load_dotenv()


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def parse_response(provider: str, data: dict) -> dict:
    """
    Parse a raw JSON response from any provider into a unified dict:
      {
        "type":    "text" | "tool_call" | "refusal" | "unknown",
        "content": str | list,          # text string or list of tool calls
        "raw":     dict                 # original provider response
      }
    """
    if provider == "openai":
        choice = data["choices"][0]
        message = choice["message"]
        finish = choice.get("finish_reason", "")

        if finish == "tool_calls" or message.get("tool_calls"):
            return {
                "type": "tool_call",
                "content": message["tool_calls"],
                "raw": data,
            }
        if message.get("refusal"):
            return {
                "type": "refusal",
                "content": message["refusal"],
                "raw": data,
            }
        return {
            "type": "text",
            "content": message.get("content", ""),
            "raw": data,
        }

    elif provider == "anthropic":
        stop = data.get("stop_reason", "")
        content_blocks = data.get("content", [])

        if stop == "tool_use":
            tool_calls = [b for b in content_blocks if b.get("type") == "tool_use"]
            return {
                "type": "tool_call",
                "content": tool_calls,
                "raw": data,
            }
        text_parts = [b["text"] for b in content_blocks if b.get("type") == "text"]
        return {
            "type": "text",
            "content": "\n".join(text_parts),
            "raw": data,
        }

    elif provider == "gemini":
        candidates = data.get("candidates", [])
        if not candidates:
            return {"type": "unknown", "content": None, "raw": data}

        parts = candidates[0].get("content", {}).get("parts", [])
        tool_calls = [p for p in parts if "functionCall" in p]
        if tool_calls:
            return {
                "type": "tool_call",
                "content": tool_calls,
                "raw": data,
            }
        text = "".join(p.get("text", "") for p in parts if "text" in p)
        return {
            "type": "text",
            "content": text,
            "raw": data,
        }

    return {"type": "unknown", "content": None, "raw": data}


# ---------------------------------------------------------------------------
# Provider callers
# ---------------------------------------------------------------------------

def call_openai(
    messages: list[dict],
    model: str = "gpt-4o-mini",
    api_key: str | None = None,
    tools: list[dict] | None = None,
    **kwargs: Any,
) -> dict:
    """
    Call the OpenAI chat completions endpoint.
    API key is read from OPENAI_API_KEY env var if not passed explicitly.
    """
    api_key = api_key or os.environ["OPENAI_API_KEY"]
    payload: dict[str, Any] = {"model": model, "messages": messages, **kwargs}
    if tools:
        payload["tools"] = tools

    with httpx.Client() as client:
        response = client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=60,
        )
    response.raise_for_status()
    return parse_response("openai", response.json())


def call_anthropic(
    messages: list[dict],
    model: str = "claude-3-5-haiku-20241022",
    api_key: str | None = None,
    system: str | None = None,
    tools: list[dict] | None = None,
    max_tokens: int = 1024,
    **kwargs: Any,
) -> dict:
    """
    Call the Anthropic messages endpoint.
    API key is read from ANTHROPIC_API_KEY env var if not passed explicitly.
    """
    api_key = api_key or os.environ["ANTHROPIC_API_KEY"]
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        **kwargs,
    }
    if system:
        payload["system"] = system
    if tools:
        payload["tools"] = tools

    with httpx.Client() as client:
        response = client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=60,
        )
    response.raise_for_status()
    return parse_response("anthropic", response.json())


def call_gemini(
    messages: list[dict],
    model: str = "gemini-2.0-flash",
    api_key: str | None = None,
    tools: list[dict] | None = None,
    **kwargs: Any,
) -> dict:
    """
    Call the Google Gemini generateContent endpoint.
    API key is read from GEMINI_API_KEY env var if not passed explicitly.

    messages format: [{"role": "user"|"model", "parts": [{"text": "..."}]}]
    """
    api_key = api_key or os.environ["GEMINI_API_KEY"]
    payload: dict[str, Any] = {"contents": messages, **kwargs}
    if tools:
        payload["tools"] = tools

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    with httpx.Client() as client:
        response = client.post(
            url,
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=60,
        )
    response.raise_for_status()
    return parse_response("gemini", response.json())


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

PROVIDERS = {
    "openai": call_openai,
    "anthropic": call_anthropic,
    "gemini": call_gemini,
}


def call_llm(
    provider: str,
    messages: list[dict],
    model: str | None = None,
    api_key: str | None = None,
    **kwargs: Any,
) -> dict:
    """
    Unified caller. Returns:
      {"type": "text"|"tool_call"|"refusal"|"unknown", "content": ..., "raw": ...}

    Examples
    --------
    # OpenAI
    result = call_llm("openai", [{"role": "user", "content": "Hi"}])

    # Anthropic
    result = call_llm("anthropic", [{"role": "user", "content": "Hi"}])

    # Gemini
    result = call_llm(
        "gemini",
        [{"role": "user", "parts": [{"text": "Hi"}]}],
    )
    """
    provider = provider.lower()
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider '{provider}'. Choose from: {list(PROVIDERS)}")

    call_kwargs: dict[str, Any] = {}
    if model:
        call_kwargs["model"] = model
    if api_key:
        call_kwargs["api_key"] = api_key
    call_kwargs.update(kwargs)

    return PROVIDERS[provider](messages, **call_kwargs)
