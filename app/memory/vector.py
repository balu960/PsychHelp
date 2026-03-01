"""Vector memory via pgvector (PostgreSQL). Disabled when using SQLite."""
from pyprojroot import here

root_dir = here()

import uuid

from app.config import (
    DATABASE_URL,
    EMBEDDING_DIM,
    MEMORY_TOP_K,
    VECTOR_TABLE,
)
from app.memory.embedding import embed

_pool = None


def _is_postgres() -> bool:
    return DATABASE_URL.strip().startswith("postgresql")


def _pg_dsn() -> str:
    """Asyncpg DSN (postgresql://...)."""
    url = DATABASE_URL.strip()
    if url.startswith("postgresql+asyncpg://"):
        return url.replace("postgresql+asyncpg://", "postgresql://", 1)
    if url.startswith("postgresql://"):
        return url
    return ""


def _vector_str(vec: list[float]) -> str:
    """Format embedding for PostgreSQL vector type."""
    return "[" + ",".join(str(x) for x in vec) + "]"


async def _get_pool():
    global _pool
    if _pool is None:
        import asyncpg

        dsn = _pg_dsn()
        if not dsn:
            return None
        _pool = await asyncpg.create_pool(dsn, min_size=1, max_size=5, command_timeout=60)
    return _pool


async def init_vector_store(vector_size: int | None = None):
    """Create pgvector extension and psych_memory table. No-op when DATABASE_URL is SQLite."""
    if not _is_postgres():
        return
    dim = vector_size if vector_size is not None else EMBEDDING_DIM
    pool = await _get_pool()
    if not pool:
        return
    async with pool.acquire() as conn:
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {VECTOR_TABLE} (
                id uuid PRIMARY KEY,
                user_id text NOT NULL,
                text text NOT NULL,
                emotion text,
                created_at timestamptz DEFAULT now(),
                embedding vector({dim})
            )
            """
        )


async def add_memory(
    user_id: str,
    text: str,
    emotion: str | None = None,
    timestamp: str | None = None,
):
    """Embed and insert one row. No-op when using SQLite."""
    if not _is_postgres():
        return
    pool = await _get_pool()
    if not pool:
        return
    vector = embed(text)
    point_id = uuid.uuid4()
    emb_str = _vector_str(vector)
    async with pool.acquire() as conn:
        await conn.execute(
            f"""
            INSERT INTO {VECTOR_TABLE} (id, user_id, text, emotion, embedding)
            VALUES ($1, $2, $3, $4, $5::vector)
            """,
            point_id,
            user_id,
            text,
            emotion,
            emb_str,
        )


async def search_memory(
    user_id: str, query_text: str, top_k: int | None = None
) -> list[dict]:
    """Similarity search by embedding. Returns [] when using SQLite or no results."""
    if not _is_postgres():
        return []
    pool = await _get_pool()
    if not pool:
        return []
    top_k = top_k or MEMORY_TOP_K
    query_vector = embed(query_text)
    emb_str = _vector_str(query_vector)
    async with pool.acquire() as conn:
        # <=> is cosine distance in pgvector (lower is more similar)
        rows = await conn.fetch(
            f"""
            SELECT text, 1 - (embedding <=> $1::vector) AS score
            FROM {VECTOR_TABLE}
            ORDER BY embedding <=> $1::vector
            LIMIT $2
            """,
            emb_str,
            top_k,
        )
    return [{"text": r["text"], "score": float(r["score"])} for r in rows]
