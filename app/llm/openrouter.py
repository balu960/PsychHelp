"""OpenRouter API client for chat and embeddings."""
from pyprojroot import here

root_dir = here()

from typing import Iterator, List

import httpx

from app.config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    OPENROUTER_MODEL,
    OPENROUTER_EMBEDDING_MODEL,
    OPENROUTER_MAX_TOKENS,
    LLM_TIMEOUT_SECONDS,
)


def chat(messages: list[dict], model: str | None = None) -> str:
    """Generate a response via OpenRouter chat completions API.
    messages: [{"role": "user"|"system"|"assistant", "content": "..."}]
    """
    if not messages:
        raise ValueError("messages cannot be empty")
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    url = f"{OPENROUTER_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model or OPENROUTER_MODEL,
        "messages": [{"role": m["role"], "content": (m.get("content") or "").strip()} for m in messages],
    }
    with httpx.Client(timeout=LLM_TIMEOUT_SECONDS) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices")
    if not choices or not isinstance(choices, list):
        raise RuntimeError("OpenRouter chat response missing choices")
    msg = choices[0].get("message")
    if not msg or not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    return (content or "").strip()


def chat_stream(messages: list[dict], model: str | None = None) -> Iterator[str]:
    """Stream response via OpenRouter chat completions with stream=True. Yields content deltas."""
    if not messages:
        raise ValueError("messages cannot be empty")
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    url = f"{OPENROUTER_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model or OPENROUTER_MODEL,
        "messages": [{"role": m["role"], "content": (m.get("content") or "").strip()} for m in messages],
        "stream": True,
        "max_tokens": OPENROUTER_MAX_TOKENS,
    }
    with httpx.Client(timeout=LLM_TIMEOUT_SECONDS) as client:
        with client.stream("POST", url, headers=headers, json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.strip():
                    continue
                if line.startswith("data: "):
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        return
                    try:
                        import json as _json
                        data = _json.loads(data_str)
                        choices = data.get("choices") or []
                        if choices and isinstance(choices[0], dict):
                            delta = (choices[0].get("delta") or {})
                            content = delta.get("content")
                            if content and isinstance(content, str):
                                yield content
                    except (ValueError, TypeError, KeyError):
                        continue


def create_embedding(text: str) -> List[float]:
    """Create a single vector embedding via OpenRouter embeddings API."""
    if not text or not text.strip():
        raise ValueError("Text cannot be empty for embedding")
    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY is not set")
    url = f"{OPENROUTER_BASE_URL}/embeddings"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": OPENROUTER_EMBEDDING_MODEL,
        "input": text.strip(),
    }
    with httpx.Client(timeout=LLM_TIMEOUT_SECONDS) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
    data = resp.json()
    if not data.get("data") or not isinstance(data["data"], list):
        raise RuntimeError("OpenRouter embeddings response missing data")
    emb = data["data"][0].get("embedding")
    if not emb or not isinstance(emb, list):
        raise RuntimeError("OpenRouter embeddings response missing embedding")
    return [float(x) for x in emb]
