"""Ollama Cloud client for chat (and optional embeddings)."""
from pyprojroot import here

root_dir = here()

from app.config import OLLAMA_API_KEY, OLLAMA_HOST, OLLAMA_MODEL


def get_headers():
    return {"Authorization": f"Bearer {OLLAMA_API_KEY}"} if OLLAMA_API_KEY else {}


def create_client():
    from ollama import Client

    return Client(host=OLLAMA_HOST, headers=get_headers())


# Singleton for reuse across nodes
_ollama_client = None


def ollama_client():
    global _ollama_client
    if _ollama_client is None:
        _ollama_client = create_client()
    return _ollama_client


def chat(messages: list[dict], model: str | None = None, stream: bool = False):
    """Call Ollama Cloud chat. messages: [{"role": "user"|"system"|"assistant", "content": "..."}]."""
    client = ollama_client()
    model = model or OLLAMA_MODEL
    if stream:
        return client.chat(model, messages, stream=True)
    response = client.chat(model, messages)
    return response.get("message", {}).get("content", "")


def chat_stream(messages: list[dict], model: str | None = None):
    """Stream chat response from Ollama Cloud."""
    client = ollama_client()
    model = model or OLLAMA_MODEL
    for part in client.chat(model, messages, stream=True):
        content = (part.get("message") or {}).get("content") or ""
        if content:
            yield content
