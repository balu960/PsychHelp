"""SQL conversation and profile storage (PostgreSQL or SQLite)."""
from pyprojroot import here

root_dir = here()

from datetime import datetime
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from app.config import DATABASE_URL

# Normalize URL for async: postgresql:// -> postgresql+asyncpg://
_db_url = DATABASE_URL
if _db_url.startswith("postgresql://"):
    _db_url = _db_url.replace("postgresql://", "postgresql+asyncpg://", 1)
elif _db_url.startswith("sqlite://"):
    _db_url = _db_url.replace("sqlite://", "sqlite+aiosqlite://", 1)

# NullPool for SQLite so each session gets its own connection; avoids "no active connection"
# when the request is cancelled during streaming (client disconnect).
if "sqlite" in DATABASE_URL.lower():
    from sqlalchemy.pool import NullPool
    engine = create_async_engine(_db_url, echo=False, poolclass=NullPool)
else:
    engine = create_async_engine(_db_url, echo=False)
async_session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class ConversationRow(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(index=True)
    session_id: Mapped[str | None] = mapped_column(default=None)
    role: Mapped[str] = mapped_column()  # user | assistant
    content: Mapped[str] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)


class EpisodicRow(Base):
    """Episodic memory: specific facts/events the user shared (e.g. name, preferences)."""
    __tablename__ = "episodic_memory"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(index=True)
    content: Mapped[str] = mapped_column()  # e.g. "User's name is Balaji"
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)


class ConversationSummaryRow(Base):
    """Running summary of older conversation (incremental); window of recent turns kept separate."""
    __tablename__ = "conversation_summary"

    user_id: Mapped[str] = mapped_column(primary_key=True)
    summary_text: Mapped[str] = mapped_column(default="")
    last_summarized_count: Mapped[int] = mapped_column(default=0)  # number of turns already in summary
    updated_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)


class CalendarEventRow(Base):
    """User calendar events for RAG and scheduling."""
    __tablename__ = "calendar_events"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(index=True)
    title: Mapped[str] = mapped_column()
    description: Mapped[str | None] = mapped_column(default=None)
    start_at: Mapped[datetime] = mapped_column()
    end_at: Mapped[datetime | None] = mapped_column(default=None)
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)
    reminder_sent_at: Mapped[datetime | None] = mapped_column(default=None)


async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    # Migration: add reminder_sent_at to calendar_events if missing (existing DBs)
    await _add_reminder_sent_at_if_missing()


async def _add_reminder_sent_at_if_missing():
    """Add reminder_sent_at column to calendar_events if it doesn't exist."""
    async with async_session_factory() as session:
        if "sqlite" in DATABASE_URL.lower():
            await session.execute(text("PRAGMA table_info(calendar_events)"))
            # We need to check column list; run_sync style. Use raw connection.
    async with engine.begin() as conn:
        if "sqlite" in DATABASE_URL.lower():
            def _check_sqlite(conn_sync):
                cur = conn_sync.execute(text("PRAGMA table_info(calendar_events)"))
                rows = cur.fetchall()
                if not any(len(r) > 1 and r[1] == "reminder_sent_at" for r in rows):
                    conn_sync.execute(text("ALTER TABLE calendar_events ADD COLUMN reminder_sent_at DATETIME"))
            await conn.run_sync(_check_sqlite)
        else:
            # PostgreSQL: add column if not exists
            await conn.execute(text(
                "ALTER TABLE calendar_events ADD COLUMN IF NOT EXISTS reminder_sent_at TIMESTAMP"
            ))


async def get_sql_memory(user_id: str, session_id: str | None = None, last_n: int = 10) -> list[dict]:
    """Load last N conversation turns for context."""
    async with async_session_factory() as session:
        if session_id:
            result = await session.execute(
                text(
                    "SELECT role, content, created_at FROM conversations "
                    "WHERE user_id = :user_id AND (session_id IS NULL OR session_id = :sid) "
                    "ORDER BY id DESC LIMIT :limit"
                ),
                {"user_id": user_id, "sid": session_id, "limit": last_n},
            )
        else:
            result = await session.execute(
                text(
                    "SELECT role, content, created_at FROM conversations "
                    "WHERE user_id = :user_id ORDER BY id DESC LIMIT :limit"
                ),
                {"user_id": user_id, "limit": last_n},
            )
        rows = result.fetchall()
    # Reverse so chronological
    out = [{"role": r[0], "content": r[1], "created_at": str(r[2])} for r in reversed(rows)]
    return out


async def add_turn(user_id: str, role: str, content: str, session_id: str | None = None):
    async with async_session_factory() as session:
        row = ConversationRow(
            user_id=user_id,
            session_id=session_id,
            role=role,
            content=content,
        )
        session.add(row)
        await session.commit()


async def get_episodic_memory(user_id: str, last_n: int = 15) -> list[dict]:
    """Load last N episodic facts (e.g. name, preferences) for the user."""
    async with async_session_factory() as session:
        result = await session.execute(
            text(
                "SELECT content, created_at FROM episodic_memory "
                "WHERE user_id = :user_id ORDER BY id DESC LIMIT :limit"
            ),
            {"user_id": user_id, "limit": last_n},
        )
        rows = result.fetchall()
    return [{"content": r[0], "created_at": str(r[1])} for r in reversed(rows)]


async def add_episodic_fact(user_id: str, content: str):
    """Store one episodic fact (e.g. \"User's name is Balaji\")."""
    async with async_session_factory() as session:
        row = EpisodicRow(user_id=user_id, content=content.strip())
        session.add(row)
        await session.commit()


async def get_conversation_turn_count(user_id: str, session_id: str | None = None) -> int:
    """Total number of conversation turns for this user (and optional session)."""
    async with async_session_factory() as session:
        if session_id:
            result = await session.execute(
                text(
                    "SELECT COUNT(*) FROM conversations "
                    "WHERE user_id = :user_id AND (session_id IS NULL OR session_id = :sid)"
                ),
                {"user_id": user_id, "sid": session_id},
            )
        else:
            result = await session.execute(
                text("SELECT COUNT(*) FROM conversations WHERE user_id = :user_id"),
                {"user_id": user_id},
            )
        return result.scalar() or 0


async def get_turns_chunk(
    user_id: str,
    session_id: str | None,
    offset: int,
    limit: int,
) -> list[dict]:
    """Get a chunk of turns in chronological order (for summarization). offset/limit are 0-based."""
    async with async_session_factory() as session:
        if session_id:
            result = await session.execute(
                text(
                    "SELECT role, content FROM conversations "
                    "WHERE user_id = :user_id AND (session_id IS NULL OR session_id = :sid) "
                    "ORDER BY id ASC LIMIT :lim OFFSET :off"
                ),
                {"user_id": user_id, "sid": session_id, "lim": limit, "off": offset},
            )
        else:
            result = await session.execute(
                text(
                    "SELECT role, content FROM conversations "
                    "WHERE user_id = :user_id ORDER BY id ASC LIMIT :lim OFFSET :off"
                ),
                {"user_id": user_id, "lim": limit, "off": offset},
            )
        rows = result.fetchall()
    return [{"role": r[0], "content": (r[1] or "")[:500]} for r in rows]


async def get_summary(user_id: str) -> str:
    """Get the running conversation summary for this user, or empty string."""
    rec = await get_summary_record(user_id)
    return (rec.get("summary_text") or "").strip()


async def get_summary_record(user_id: str) -> dict:
    """Get summary_text and last_summarized_count for this user."""
    async with async_session_factory() as session:
        result = await session.execute(
            text(
                "SELECT summary_text, last_summarized_count FROM conversation_summary WHERE user_id = :user_id"
            ),
            {"user_id": user_id},
        )
        row = result.fetchone()
    if not row:
        return {"summary_text": "", "last_summarized_count": 0}
    return {"summary_text": row[0] or "", "last_summarized_count": row[1] or 0}


async def upsert_summary(
    user_id: str,
    summary_text: str,
    last_summarized_count: int,
):
    """Insert or update the running summary and last_summarized_count."""
    async with async_session_factory() as session:
        await session.execute(
            text(
                "INSERT INTO conversation_summary (user_id, summary_text, last_summarized_count, updated_at) "
                "VALUES (:user_id, :summary_text, :last_count, CURRENT_TIMESTAMP) "
                "ON CONFLICT (user_id) DO UPDATE SET "
                "summary_text = :summary_text, last_summarized_count = :last_count, updated_at = CURRENT_TIMESTAMP"
            ),
            {
                "user_id": user_id,
                "summary_text": summary_text,
                "last_count": last_summarized_count,
            },
        )
        await session.commit()


# ---- Calendar events ----

async def create_calendar_event(
    user_id: str,
    title: str,
    start_at: datetime,
    description: str | None = None,
    end_at: datetime | None = None,
) -> int:
    """Create a calendar event. Returns the new event id."""
    async with async_session_factory() as session:
        row = CalendarEventRow(
            user_id=user_id,
            title=title.strip(),
            description=description.strip() if description else None,
            start_at=start_at,
            end_at=end_at,
        )
        session.add(row)
        await session.commit()
        await session.refresh(row)
        return row.id


async def get_calendar_events(
    user_id: str,
    from_ts: datetime | None = None,
    to_ts: datetime | None = None,
    limit: int = 100,
) -> list[dict]:
    """List calendar events for user, optionally in [from_ts, to_ts]. Chronological order."""
    async with async_session_factory() as session:
        q = (
            "SELECT id, title, description, start_at, end_at, created_at FROM calendar_events "
            "WHERE user_id = :user_id "
        )
        params: dict = {"user_id": user_id, "limit": limit}
        if from_ts is not None:
            q += "AND start_at >= :from_ts "
            params["from_ts"] = from_ts
        if to_ts is not None:
            q += "AND start_at <= :to_ts "
            params["to_ts"] = to_ts
        q += "ORDER BY start_at ASC LIMIT :limit"
        result = await session.execute(text(q), params)
        rows = result.fetchall()
    return [
        {
            "id": r[0],
            "title": r[1],
            "description": r[2],
            "start_at": r[3].isoformat() if hasattr(r[3], "isoformat") else str(r[3]),
            "end_at": r[4].isoformat() if r[4] and hasattr(r[4], "isoformat") else (str(r[4]) if r[4] else None),
            "created_at": r[5].isoformat() if hasattr(r[5], "isoformat") else str(r[5]),
        }
        for r in rows
    ]


async def get_events_due_for_reminder(now: datetime) -> list[dict]:
    """Events that have started (start_at <= now) and reminder not yet sent. All users."""
    async with async_session_factory() as session:
        result = await session.execute(
            text(
                "SELECT id, user_id, title, description, start_at FROM calendar_events "
                "WHERE start_at <= :now AND reminder_sent_at IS NULL ORDER BY start_at ASC"
            ),
            {"now": now},
        )
        rows = result.fetchall()
    return [
        {
            "id": r[0],
            "user_id": r[1],
            "title": r[2],
            "description": r[3],
            "start_at": r[4].isoformat() if hasattr(r[4], "isoformat") else str(r[4]),
        }
        for r in rows
    ]


async def mark_reminder_sent(event_id: int) -> None:
    """Set reminder_sent_at = now for the event."""
    async with async_session_factory() as session:
        await session.execute(
            text(
                "UPDATE calendar_events SET reminder_sent_at = CURRENT_TIMESTAMP WHERE id = :eid"
            ),
            {"eid": event_id},
        )
        await session.commit()
