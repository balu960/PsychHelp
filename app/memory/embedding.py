"""Embedding service abstraction: OpenRouter if API key set, else sentence-transformers."""
from pyprojroot import here

root_dir = here()

from app.config import EMBEDDING_DIM, EMBEDDING_MODEL, OPENROUTER_API_KEY

_singleton = None


def _get_sentence_transformer():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


def embedding_service():
    """Return singleton for local embeddings; no-op when using OpenRouter."""
    global _singleton
    if OPENROUTER_API_KEY:
        return None
    if _singleton is None:
        _singleton = _get_sentence_transformer()
    return _singleton


def embed(text: str) -> list[float]:
    """Embed a single string. Uses OpenRouter when OPENROUTER_API_KEY set, else sentence-transformers."""
    if OPENROUTER_API_KEY:
        from app.llm.openrouter import create_embedding

        return create_embedding(text)
    model = embedding_service()
    return model.encode(text, convert_to_numpy=True).tolist()


def embed_many(texts: list[str]) -> list[list[float]]:
    """Embed multiple strings."""
    if OPENROUTER_API_KEY:
        return [embed(t) for t in texts]
    model = embedding_service()
    return model.encode(texts, convert_to_numpy=True).tolist()


def get_embedding_dim() -> int:
    """Return vector dimension (for Qdrant collection)."""
    return EMBEDDING_DIM
