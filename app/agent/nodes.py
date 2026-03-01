"""LangGraph nodes: emotion, memory, response."""
from pyprojroot import here

root_dir = here()

import json
import logging
import re
from datetime import datetime, timezone, time as dt_time

from app.agent.state import AgentState

log = logging.getLogger("app.agent.nodes")
from app.llm.chat import chat
from app.memory.retrieval import get_all_memory
from app.memory.sql import create_calendar_event, get_calendar_events
from app.tools.python_exec import execute_python
from app.timezone_utils import today_range_utc, format_utc_iso_to_local
from app.slack_notify import send_slack_message


EMOTION_PROMPT = """Analyze the emotional content of the following message from a user in a psychological support conversation.

IMPORTANT GUIDELINES:
- If the message is only a greeting ("hi", "hello") or purely factual/informational with no emotional content, return: {"emotion": "neutral", "intensity": 0.0, "possible_cause": ""}
- Do NOT infer emotions from neutral, factual, or casual messages
- Only identify emotions that are clearly expressed or strongly implied

For messages with emotional content, reply with ONLY a valid JSON object (no markdown) containing:
- "emotion": 1-3 words describing the primary emotion (e.g., "anxiety", "sadness", "frustration", "hope", "excitement")
- "intensity": number 0.0-1.0 indicating emotional strength (0.0 = barely present, 1.0 = very intense)
- "possible_cause": brief phrase explaining what might be causing this emotion (e.g., "work deadline pressure", "relationship conflict", "recent loss")

Be conservative - when in doubt, classify as neutral.

User message:
---
{message}
---"""


def analyze_emotion(state: AgentState) -> dict:
    message = state.get("message") or ""
    analyze = state.get("analyze_emotion", True)
    log.info("Node: emotion | input_len=%d | analyze_emotion=%s", len(message), analyze)
    if not message.strip():
        log.info("Node: emotion | result=neutral (empty message)")
        return {"emotion": "neutral", "emotion_intensity": 0.0, "possible_cause": ""}
    if not analyze:
        log.info("Node: emotion | skipped by orchestrator -> neutral")
        return {"emotion": "neutral", "emotion_intensity": 0.0, "possible_cause": ""}
    prompt = EMOTION_PROMPT.format(message=message)
    content = chat([{"role": "user", "content": prompt}])
    content = (content or "").strip()
    # Strip markdown code block if present
    if content.startswith("```"):
        content = re.sub(r"^```\w*\n?", "", content).strip()
        content = re.sub(r"\n?```\s*$", "", content).strip()
    try:
        data = json.loads(content)
        intensity = float(data.get("intensity", 0.5))
        # Defensive: very short messages should not get high emotion intensity
        if len(message.strip()) <= 15 and intensity > 0.5:
            log.info("Node: emotion | short message -> clamping intensity %.2f to neutral", intensity)
            out = {"emotion": "neutral", "emotion_intensity": 0.0, "possible_cause": ""}
        else:
            out = {
                "emotion": str(data.get("emotion", "unknown"))[:100],
                "emotion_intensity": intensity,
                "possible_cause": str(data.get("possible_cause", ""))[:200],
            }
        log.info("Node: emotion | emotion=%s | intensity=%.2f | cause=%s", out["emotion"], out["emotion_intensity"], (out["possible_cause"] or "")[:50])
        return out
    except (json.JSONDecodeError, TypeError, ValueError):
        log.warning("Node: emotion | parse failed, using unknown")
        return {"emotion": "unknown", "emotion_intensity": 0.5, "possible_cause": ""}


async def retrieve_memory(state: AgentState) -> dict:
    user_id = state.get("user_id") or "default"
    message = state.get("message") or ""
    emotion = state.get("emotion") or ""
    use_vector = state.get("use_vector_retrieval", True)
    session_id = state.get("session_id")
    query = f"{message} {emotion}".strip() or "general"
    log.info("Node: memory | user_id=%s | query_len=%d | use_vector_retrieval=%s", user_id, len(query), use_vector)
    mem = await get_all_memory(user_id, session_id, query, use_vector=use_vector)
    # Keep compatibility: recent_turns = working for downstream
    state["recent_turns"] = mem["working"]
    state["working_memory"] = mem["working"]
    state["episodic_memory"] = mem["episodic"]
    log.info("Node: memory | working=%d short=%d long=%d episodic=%d | context_len=%d", len(mem["working"]), len(mem["short_term"]), len(mem["long_term"]), len(mem["episodic"]), len(mem["combined"]))
    return {"retrieved_memory": mem["combined"]}


# Safety: This assistant provides guidance only. It is not a substitute for professional
# mental health care. See SYSTEM_PROMPT and encourage professional help when appropriate.
SYSTEM_PROMPT = """You are a supportive psychological assistant. You provide emotional guidance using principles of CBT and reflective listening. You do NOT diagnose medical or psychiatric conditions and you are NOT a substitute for a therapist or doctor.

Rules:
- Be warm, clear, and helpful. Provide thoughtful responses with appropriate detail—several sentences or a paragraph when the situation warrants it.
- Always acknowledge the person's feelings and validate their experience.
- Suggest small, practical steps or coping strategies when appropriate.
- If someone describes severe distress, self-harm, suicidal thoughts, or crisis, strongly encourage them to reach out to a mental health professional or crisis line immediately.
- End with one thoughtful reflective question when it fits naturally."""

GENERAL_SYSTEM_PROMPT = """You are the front desk of a psychological guidance app. The user's message seems to be a greeting or off-topic. Reply in a friendly way in a few sentences, and gently invite them to share what's on their mind if they'd like emotional support."""

FACTUAL_SYSTEM_PROMPT = """You are a helpful assistant in a psychological guidance app. The user asked a factual question (e.g. math, definition, general knowledge). Answer clearly and helpfully—use a few sentences or a short paragraph when the topic benefits from more detail. Optionally add one line at the end inviting them to share what's on their mind if they'd like emotional support."""

# Compute: generate Python code to answer the user's request (calculation, date, expression).
CODE_GEN_PROMPT = """You are a code generator. The user wants to run Python to get an answer. Generate ONLY the Python code needed to answer their request. Rules:
- Output nothing but the code: no markdown, no explanation, no backticks.
- Use print() for the final answer so we can capture it.
- You may use: math, datetime, json, random, statistics (standard library only). No file or network access.
- For "today's date" or "current date/time" use IST (Asia/Kolkata). Example:
  from datetime import datetime
  from zoneinfo import ZoneInfo
  ist = ZoneInfo("Asia/Kolkata")
  print(datetime.now(ist).strftime("%Y-%m-%d %H:%M IST"))
- For calculations or expressions, evaluate and print the result in one line.
- Keep the code short (a few lines at most)."""

CALENDAR_EXTRACT_PROMPT = """Extract calendar intent and details from the user's message. Reply with ONLY a JSON object, no markdown.

First decide "intent":
- "list" = user wants to see their events (e.g. "what events do I have today?", "show my calendar", "what's on my calendar?")
- "create" = user wants to create/schedule a new event

If intent is "list", include "for_date": "today" or "tomorrow" or null (default today). No need for title/in_minutes/start_at_iso.

If intent is "create", include:
- "title": short event title. Default "Event" if not specified.
- "in_minutes": number of minutes from now (e.g. 30 for "half an hour"). Set null if absolute time given.
- "start_at_iso": ISO datetime string only if they give absolute date/time; otherwise null.

Examples:
"what events do I have today?" -> {{"intent": "list", "for_date": "today"}}
"show my calendar" -> {{"intent": "list", "for_date": "today"}}
"create an event after half an hour" -> {{"intent": "create", "title": "Event", "in_minutes": 30, "start_at_iso": null}}
"remind me in 1 hour" -> {{"intent": "create", "title": "Reminder", "in_minutes": 60, "start_at_iso": null}}
"add meeting tomorrow at 5pm" -> {{"intent": "create", "title": "Meeting", "in_minutes": null, "start_at_iso": "2026-03-02T17:00:00"}}

User message: {message}"""

SLACK_EXTRACT_PROMPT = """The user wants to send a message to Slack. Extract only the exact text they want to send. Reply with nothing but that text—no quotes, no "Message:", no explanation. If they said "send hi to my slack" the reply is: hi. If they said "post hello world to slack" the reply is: hello world. Keep the message short (one line)."""

COMPUTE_RESPONSE_PROMPT = """The user asked something that required running code. The code was run on the server and here is the result.

User question: {message}

Execution result:
stdout: {stdout}
stderr: {stderr}
error: {error}

Write a short, friendly reply. Use the exact stdout value as the answer. The app's default timezone is IST (Indian Standard Time); when the user asks for date or time, state it in IST (e.g. "2:30 PM IST on 1 March 2026"). If there was an error, say so simply. One or two sentences. No code blocks."""


def generate_code_for_query(message: str) -> str:
    """Ask LLM to generate Python code to answer the user's compute request. Returns code string (may be empty)."""
    prompt = f"{CODE_GEN_PROMPT}\n\nUser request: {message}"
    content = chat([{"role": "user", "content": prompt}])
    code = (content or "").strip()
    if code.startswith("```"):
        code = re.sub(r"^```\w*\n?", "", code).strip()
        code = re.sub(r"\n?```\s*$", "", code).strip()
    return code


def run_compute_and_respond(message: str) -> str:
    """Generate code for the user's message, run it, then return a natural-language response."""
    code = generate_code_for_query(message)
    if not code:
        return "I couldn't figure out what code to run for that. Try asking for a calculation (e.g. 15 * 23) or 'what is today's date?'."
    log.info("Tool (compute) | generated code (%d chars):\n%s", len(code), code)
    result = execute_python(code)
    stdout = result.get("stdout") or ""
    stderr = result.get("stderr") or ""
    error = result.get("error") or ""
    log.info(
        "Tool (compute) | result | stdout=%s stderr=%s error=%s timed_out=%s",
        repr(stdout[:200] + ("..." if len(stdout) > 200 else "")),
        repr(stderr[:200] + ("..." if len(stderr) > 200 else "")),
        repr(error)[:200] if error else "None",
        result.get("timed_out", False),
    )
    reply = chat([
        {"role": "user", "content": COMPUTE_RESPONSE_PROMPT.format(message=message, stdout=stdout, stderr=stderr, error=error)},
    ])
    return (reply or "").strip() or f"Result: {stdout or stderr or error or 'No output'}"


def send_slack_from_message(message: str) -> str:
    """Extract the text the user wants to send to Slack, send it, return response."""
    prompt = f"{SLACK_EXTRACT_PROMPT}\n\nUser said: {message}"
    content = chat([{"role": "user", "content": prompt}])
    text_to_send = (content or "").strip()
    if not text_to_send:
        return "I couldn't figure out what message to send. Try something like \"send hi to my slack\"."
    if send_slack_message(text_to_send):
        log.info("Slack: sent from chat: %s", text_to_send[:50])
        return f"Done. I've sent \"{text_to_send}\" to your Slack channel."
    return "Slack isn't configured or the message couldn't be sent. Check that SLACK_BOT_TOKEN and SLACK_CHANNEL_ID are set and the bot is in the channel."


async def create_calendar_from_message(message: str, user_id: str) -> str:
    """Handle calendar: list events or create event from message. Returns response text."""
    prompt = CALENDAR_EXTRACT_PROMPT.format(message=message)
    content = chat([{"role": "user", "content": prompt}])
    raw = (content or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```\w*\n?", "", raw).strip()
        raw = re.sub(r"\n?```\s*$", "", raw).strip()
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        log.warning("Calendar extract parse failed: %s", raw[:200])
        return "I couldn't understand that. Try 'what events do I have today?' to list events, or 'create an event in 30 minutes' to add one."
    intent = (data.get("intent") or "create").strip().lower()

    if intent == "list":
        # List events for "today" in default timezone (IST)
        start_of_day, end_of_day = today_range_utc()
        events = await get_calendar_events(user_id, from_ts=start_of_day, to_ts=end_of_day)
        log.info("Calendar: list events for today (IST) count=%d", len(events))
        if not events:
            return "You have no events scheduled for today (IST). You can add one by saying something like 'create an event in 30 minutes' or use the Calendar tab."
        lines = [f"• **{e['title']}** — {format_utc_iso_to_local(e['start_at'])}" + (f" ({e['description']})" if e.get("description") else "") for e in events]
        return "Here are your events for today (IST):\n\n" + "\n".join(lines) + "\n\nYou can also open the Calendar tab to see the full list."

    # Create flow
    title = (data.get("title") or "Event").strip() or "Event"
    in_minutes = data.get("in_minutes")
    start_at_iso = data.get("start_at_iso")

    if in_minutes is not None and isinstance(in_minutes, (int, float)):
        code = (
            "from datetime import datetime, timezone, timedelta\n"
            f"t = datetime.now(timezone.utc) + timedelta(minutes={int(in_minutes)})\n"
            "print(t.replace(tzinfo=None).isoformat())"
        )
        result = execute_python(code)
        if result.get("error") or not result.get("stdout"):
            log.warning("Calendar: failed to compute start_at: %s", result)
            return "I couldn't compute the start time. Please try again with a clear time (e.g. 'in 30 minutes')."
        start_at_iso = result["stdout"].strip().split("\n")[-1]
    if not start_at_iso or not isinstance(start_at_iso, str):
        return "I couldn't figure out when to schedule the event. Try 'in 30 minutes' or 'in 1 hour'."
    try:
        # Parse ISO to naive datetime (UTC)
        dt = datetime.fromisoformat(start_at_iso.replace("Z", "+00:00"))
        if dt.tzinfo:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    except (ValueError, TypeError):
        log.warning("Calendar: invalid start_at_iso %s", start_at_iso)
        return "I got an invalid date/time. Try 'create an event in 30 minutes'."
    try:
        eid = await create_calendar_event(user_id, title=title, start_at=dt)
        log.info("Calendar: created event id=%s title=%s start_at=%s", eid, title, start_at_iso)
        start_ist = format_utc_iso_to_local(start_at_iso)
        return f"I've added **{title}** to your calendar for {start_ist}. You can see it in the Calendar tab."
    except Exception as e:
        log.exception("Calendar: create failed %s", e)
        return "Something went wrong while creating the event. Please try again or use the Calendar tab to add it manually."


def generate_psych_response(state: AgentState) -> dict:
    message = state.get("message") or ""
    emotion = state.get("emotion") or ""
    possible_cause = state.get("possible_cause") or ""
    retrieved = state.get("retrieved_memory") or ""
    log.info("Node: psych_response | emotion=%s | context_len=%d", emotion, len(retrieved))

    user_content = f"""Emotion detected: {emotion}. Possible cause: {possible_cause}.

Relevant context:
{retrieved}

User says: {message}

Provide supportive psychological guidance. You may write a few sentences or a short paragraph as needed. End with one reflective question when it fits."""

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    response = chat(messages)
    out = (response or "").strip()
    log.info("Node: psych_response | response_len=%d", len(out))
    return {"response": out}


async def generate_general_response(state: AgentState) -> dict:
    """Used when route=general: answer factual questions, or run code for compute (date, calculator)."""
    message = state.get("message") or ""
    query_type = (state.get("query_type") or "").strip().lower()
    user_id = state.get("user_id") or "default"
    session_id = state.get("session_id")

    if query_type == "compute":
        out = run_compute_and_respond(message)
        log.info("Node: general_response | query_type=compute | response_len=%d", len(out))
        return {"response": out}

    if query_type == "calendar":
        out = await create_calendar_from_message(message, user_id)
        log.info("Node: general_response | query_type=calendar | response_len=%d", len(out))
        return {"response": out}

    if query_type == "slack":
        out = send_slack_from_message(message)
        log.info("Node: general_response | query_type=slack | response_len=%d", len(out))
        return {"response": out}

    # Use full memory (summary, episodic, short-term, working) so "give me countries I asked for" sees full history
    mem = await get_all_memory(user_id, session_id, f"{message}".strip() or "general", use_vector=True)
    context = mem["combined"]
    log.info("Node: general_response | input_len=%d | query_type=%s | context_len=%d", len(message), query_type, len(context))
    if query_type == "factual":
        system = FACTUAL_SYSTEM_PROMPT
    else:
        system = GENERAL_SYSTEM_PROMPT
    user_content = f"{context}\n\nCurrent user message: {message}" if context else message
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    response = chat(messages)
    out = (response or "").strip()
    log.info("Node: general_response | response_len=%d", len(out))
    return {"response": out}
