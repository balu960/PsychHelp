"""Load settings from environment."""
from pathlib import Path

from dotenv import load_dotenv

from pyprojroot import here

root_dir = here()
load_dotenv(root_dir / ".env")

import os

# Ollama Cloud
OLLAMA_API_KEY = os.environ.get("OLLAMA_API_KEY", "")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "https://ollama.com")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gpt-oss:120b")

# OpenRouter (optional; if set, used for LLM and optionally embeddings)
OPENROUTER_BASE_URL = os.environ.get(
    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
).rstrip("/")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "deepseek/deepseek-v3.2")
OPENROUTER_SLM_MODEL = os.environ.get("OPENROUTER_SLM_MODEL", "openai/gpt-oss-20b:nitro")
# Max tokens for chat completion (default 4096; increase for longer responses)
OPENROUTER_MAX_TOKENS = int(os.environ.get("OPENROUTER_MAX_TOKENS", "4096"))
OPENROUTER_EMBEDDING_MODEL = os.environ.get(
    "OPENROUTER_EMBEDDING_MODEL", "qwen/qwen3-embedding-4b"
)
LLM_TIMEOUT_SECONDS = int(os.environ.get("LLM_TIMEOUT_SECONDS", "180"))
# Qwen3-Embedding-4B dimension
OPENROUTER_EMBEDDING_DIM = 2560

# Database (PostgreSQL or SQLite)
DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "sqlite+aiosqlite:///./psychhelp.db",
)

# Single user (no auth)
DEFAULT_USER_ID = os.environ.get("DEFAULT_USER_ID", "default")

# Embedding: OpenRouter when OPENROUTER_API_KEY set, else sentence-transformers
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
# Dimension: 2560 for OpenRouter qwen3-embedding-4b, 384 for all-MiniLM-L6-v2
_default_embed_dim = OPENROUTER_EMBEDDING_DIM if OPENROUTER_API_KEY else 384
EMBEDDING_DIM = int(os.environ.get("EMBEDDING_DIM", str(_default_embed_dim)))

# Vector memory: pgvector table name (when using PostgreSQL)
VECTOR_TABLE = "psych_memory"
MEMORY_TOP_K = int(os.environ.get("MEMORY_TOP_K", "5"))

# Slack: notify when calendar event starts (optional)
SLACK_BOT_TOKEN = os.environ.get("SLACK_BOT_TOKEN", "")
SLACK_CHANNEL_ID = os.environ.get("SLACK_CHANNEL_ID", "")

# Default timezone for "today", reminders, and user-facing time (IST = Asia/Kolkata)
DEFAULT_TIMEZONE = os.environ.get("DEFAULT_TIMEZONE", "Asia/Kolkata")
