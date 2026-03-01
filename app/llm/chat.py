"""Unified chat: OpenRouter if OPENROUTER_API_KEY set, else Ollama Cloud."""
from pyprojroot import here

root_dir = here()

from typing import Iterator

from app.config import OPENROUTER_API_KEY


def chat(messages: list[dict], model: str | None = None) -> str:
    """Single entry point: uses OpenRouter or Ollama based on config."""
    if OPENROUTER_API_KEY:
        from app.llm.openrouter import chat as openrouter_chat

        return openrouter_chat(messages, model=model)
    from app.llm.ollama_cloud import chat as ollama_chat

    return ollama_chat(messages, model=model, stream=False)


def chat_stream(messages: list[dict], model: str | None = None) -> Iterator[str]:
    """Stream response chunks. Uses OpenRouter or Ollama based on config."""
    if OPENROUTER_API_KEY:
        from app.llm.openrouter import chat_stream as openrouter_stream

        yield from openrouter_stream(messages, model=model)
    else:
        from app.llm.ollama_cloud import chat_stream as ollama_stream

        yield from ollama_stream(messages, model=model)
