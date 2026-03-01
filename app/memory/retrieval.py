"""Unified retrieval: summary, working, short-term, long-term, episodic memory, and calendar."""
from pyprojroot import here

root_dir = here()

import logging
from datetime import datetime, timedelta, timezone

from app.memory.sql import get_sql_memory, get_episodic_memory, get_summary, get_calendar_events
from app.memory.vector import search_memory

log = logging.getLogger("app.memory.retrieval")

# Sizes for each memory type
WORKING_LAST_N = 5   # current focus: last 5 turns (always included)
SHORT_TERM_LAST_N = 25  # recent conversation (last 12 shown in context)
LONG_TERM_TOP_K = 8  # semantic search hits (more relevant context)
EPISODIC_LAST_N = 20  # recalled facts about the user (more comprehensive)
CALENDAR_DAYS_AHEAD = 30  # upcoming events to include in RAG context


async def get_calendar_context(
    user_id: str,
    from_ts: datetime | None = None,
    to_ts: datetime | None = None,
) -> list[dict]:
    """Events in [from_ts, to_ts]. Default: from now to CALENDAR_DAYS_AHEAD. Uses naive UTC for DB."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    if from_ts is None:
        from_ts = now
    else:
        from_ts = from_ts.astimezone(timezone.utc).replace(tzinfo=None) if from_ts.tzinfo else from_ts
    if to_ts is None:
        to_ts = now + timedelta(days=CALENDAR_DAYS_AHEAD)
    else:
        to_ts = to_ts.astimezone(timezone.utc).replace(tzinfo=None) if to_ts.tzinfo else to_ts
    return await get_calendar_events(user_id, from_ts=from_ts, to_ts=to_ts, limit=50)


async def get_all_memory(
    user_id: str,
    session_id: str | None,
    query: str,
    use_vector: bool = True,
) -> dict:
    """
    Retrieve summary + working, short-term, long-term, and episodic memory.
    Returns dict with keys: prior_summary, working, short_term, long_term, episodic, combined.
    """
    # Prior summary: running summary of older conversation (no need to send full history)
    prior_summary = await get_summary(user_id)

    # Working memory: last few turns (moving window)
    working_turns = await get_sql_memory(user_id, session_id=session_id, last_n=WORKING_LAST_N)
    working = working_turns

    # Short-term memory: broader recent conversation
    short_term_turns = await get_sql_memory(user_id, session_id=session_id, last_n=SHORT_TERM_LAST_N)
    short_term = short_term_turns

    # Long-term memory: semantic search (vector)
    long_term = []
    if use_vector:
        long_term = await search_memory(user_id, query, top_k=LONG_TERM_TOP_K)

    # Episodic memory: stored facts about the user (name, preferences, etc.)
    episodic_list = await get_episodic_memory(user_id, last_n=EPISODIC_LAST_N)
    episodic = [e["content"] for e in episodic_list]

    # Calendar: upcoming events (RAG over calendar)
    calendar_events = await get_calendar_context(user_id)

    # Build combined string: summary, calendar, episodic, long-term, short-term, working
    parts = []
    if prior_summary:
        parts.append("Summary of earlier conversation:")
        parts.append(prior_summary)
        parts.append("")  # Add spacing
    if calendar_events:
        parts.append("User's upcoming calendar events:")
        for ev in calendar_events:
            start = ev.get("start_at", "")
            title = ev.get("title", "")
            desc = ev.get("description") or ""
            line = f"  • {start}: {title}"
            if desc:
                line += f" — {desc[:80]}{'…' if len(desc) > 80 else ''}"
            parts.append(line)
        parts.append("")  # Add spacing
    if episodic:
        parts.append("Key facts about the user:")
        for e in episodic:
            parts.append(f"  • {e}")
        parts.append("")  # Add spacing
    if long_term:
        parts.append("Relevant past context:")
        for r in long_term:
            parts.append(f"  • {r['text']}")
        parts.append("")  # Add spacing
    if short_term:
        parts.append("Recent conversation history:")
        for t in short_term[-20:]:  # Last 20 of 25 so "list what I asked" queries see full history
            role = "User" if t['role'] == 'user' else "Assistant"
            content = t['content'][:300] + ("..." if len(t['content']) > 300 else "")
            parts.append(f"  {role}: {content}")
        parts.append("")  # Add spacing
    if working:
        parts.append("Current conversation focus:")
        for t in working:
            role = "User" if t['role'] == 'user' else "Assistant"
            content = t['content'][:350] + ("..." if len(t['content']) > 350 else "")
            parts.append(f"  {role}: {content}")

    combined = "\n".join(parts) if parts else "No prior context."

    log.info(
        "Memory | summary=%s working=%d short_term=%d long_term=%d episodic=%d calendar=%d",
        "yes" if prior_summary else "no",
        len(working),
        len(short_term),
        len(long_term),
        len(episodic),
        len(calendar_events),
    )
    return {
        "prior_summary": prior_summary,
        "working": working,
        "short_term": short_term,
        "long_term": long_term,
        "episodic": episodic,
        "calendar_events": calendar_events,
        "combined": combined,
    }
