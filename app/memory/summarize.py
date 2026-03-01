"""Incremental conversation summarization: merge previous summary + new turns into updated summary."""
from pyprojroot import here

root_dir = here()

import logging
from app.llm.chat import chat
from app.config import OPENROUTER_SLM_MODEL, OPENROUTER_API_KEY
from app.memory.sql import (
    get_conversation_turn_count,
    get_turns_chunk,
    get_summary_record,
    upsert_summary,
)

log = logging.getLogger("app.memory.summarize")

# How many recent turns to keep as raw window (not in summary)
SUMMARY_WINDOW = 5
# Minimum turns before we start summarizing; then update every this many new turns
SUMMARY_STEP = 5
MIN_TURNS_TO_SUMMARIZE = 10

SUMMARY_PROMPT = """You are summarizing a supportive psychological chat conversation for context in future interactions. Update the previous summary by incorporating the new conversation turns below.

IMPORTANT: Preserve and synthesize:
- User's personal details (name, background, preferences)
- Main topics discussed and any progress made
- Overall emotional journey and current state
- Key insights, decisions, or action items

Write a cohesive summary in 4-8 sentences. Focus on what matters for understanding the user's ongoing situation and providing continuity. Use third person (e.g. "The user expressed...", "They discussed...").

Previous summary:
---
{previous_summary}
---

New conversation turns to incorporate:
---
{new_turns}
---

Updated summary (4-8 sentences, no preamble):"""

INITIAL_SUMMARY_PROMPT = """Summarize this psychological support chat conversation for future context. Focus on:
- User's background and personal details
- Main topics and concerns discussed
- Emotional themes and progress
- Key insights or decisions made

Write a summary in 4-8 sentences using third person. Be thorough but concise.

Conversation:
---
{turns}
---

Summary (4-8 sentences, no preamble):"""


def _format_turns(turns: list[dict]) -> str:
    return "\n".join(f"{t['role']}: {t['content']}" for t in turns)


def merge_summary(previous_summary: str, new_turns: list[dict]) -> str:
    """Merge previous summary with new turns via LLM. Returns updated summary text."""
    if not new_turns:
        return previous_summary or ""
    new_turns_str = _format_turns(new_turns)
    if not (previous_summary or "").strip():
        prompt = INITIAL_SUMMARY_PROMPT.format(turns=new_turns_str)
    else:
        prompt = SUMMARY_PROMPT.format(
            previous_summary=(previous_summary or "").strip(),
            new_turns=new_turns_str,
        )
    model = OPENROUTER_SLM_MODEL if OPENROUTER_API_KEY else None
    try:
        out = chat([{"role": "user", "content": prompt}], model=model)
        return (out or "").strip()[:2000]
    except Exception as e:
        log.warning("Summary merge failed: %s", e)
        return previous_summary or ""


async def maybe_update_summary(user_id: str, session_id: str | None = None) -> None:
    """
    If there are enough new turns since last summary, fold them into the running summary.
    Keeps last SUMMARY_WINDOW turns as raw; everything older is summarized.
    """
    total = await get_conversation_turn_count(user_id, session_id)
    if total < MIN_TURNS_TO_SUMMARIZE:
        return
    record = await get_summary_record(user_id)
    last_summarized = record["last_summarized_count"]
    # Turns to fold in: from last_summarized up to (total - SUMMARY_WINDOW)
    new_count = total - SUMMARY_WINDOW - last_summarized
    if new_count < SUMMARY_STEP:
        return
    offset = last_summarized
    limit = total - SUMMARY_WINDOW - last_summarized
    chunk = await get_turns_chunk(user_id, session_id, offset, limit)
    if not chunk:
        return
    previous = record.get("summary_text") or ""
    new_summary = merge_summary(previous, chunk)
    new_last = total - SUMMARY_WINDOW
    await upsert_summary(user_id, new_summary, new_last)
    log.info(
        "Summary updated | user_id=%s | turns_folded=%d | new_last_summarized=%d",
        user_id,
        len(chunk),
        new_last,
    )
