"""Root agent: structured output (greeting vs query, query type) and route. Uses SLM."""
from pyprojroot import here

root_dir = here()

import json
import logging
import re
from app.agent.state import AgentState
from app.agent.schemas import RootAgentOutput
from app.llm.chat import chat
from app.config import OPENROUTER_API_KEY, OPENROUTER_SLM_MODEL

log = logging.getLogger("app.agent.router")

# Exact JSON shape for the SLM (structured output)
ROUTER_STRUCTURED_PROMPT = """You are a message classifier for a psychological guidance assistant. Analyze the user message and output a JSON object with exactly these three fields:

1. is_greeting: true if the message is ONLY a simple greeting ("hi", "hello", "hey there") with no other substantive content; false otherwise.

2. route: Choose "psych" if the message involves:
   - Emotional experiences or feelings
   - Mental health concerns or stress
   - Relationship or personal challenges
   - Seeking emotional support or guidance
   Choose "general" if the message is:
   - A simple greeting
   - A factual question (math, definitions, general knowledge)
   - Casual conversation or off-topic discussion

3. query_type: Select the most specific category:
   - "greeting" (pure greeting with no other intent)
   - "psych" (emotional support, therapy-like topics)
   - "factual" (questions seeking facts/information—NOT current date/time)
   - "compute" (MUST use for: current date, current time, "check the time again", calculations, run code)
   - "calendar" (user wants to create or schedule a calendar event: "create an event", "add to calendar", "remind me in X")
   - "slack" (user wants to send or post a message to Slack: "send X to slack", "post to slack", "message my slack")
   - "off_topic" (casual chat, jokes, unrelated topics)
   - "other" (doesn't fit above categories)

Always choose "compute" when the user asks for current date/time or to "check again" / "what time is it" / "time now"—so we execute code and return the actual current value, not something from conversation history.

Be precise in your classification. Reply with ONLY valid JSON, no markdown or explanation.

Example: {{"is_greeting": false, "route": "psych", "query_type": "psych"}}
Example for time: {{"is_greeting": false, "route": "general", "query_type": "compute"}}

User message:
---
{message}
---"""


# Used by orchestrator for fast path (short/greeting -> skip emotion)
GREETING_WORDS = frozenset({"hi", "hello", "hey", "hola", "yo", "sup", "hiya", "greetings", "howdy"})
MAX_GREETING_LEN = 25

# Phrases that mean "give me current time/date" -> must run compute, not answer from memory
TIME_DATE_PHRASES = (
    "check again", "current time", "today's date", "what time", "time now", "date now",
    "check the time", "current date", "time again", "date again", "what's the time",
    "what is the time", "what is today's date",
)
CALENDAR_PHRASES = (
    "create an event", "create event", "add to calendar", "add event", "schedule",
    "remind me", "set a reminder", "calendar event", "after half an hour", "in 30 minutes",
)
SLACK_PHRASES = (
    "send ", "to slack", "to my slack", "post to slack", "message slack",
    "slack message", "post on slack",
)


def _is_current_time_date_request(message: str) -> bool:
    """True if the user is asking for current time or date (we should run code, not use memory)."""
    s = message.strip().lower()
    return any(p in s for p in TIME_DATE_PHRASES)


def _is_calendar_request(message: str) -> bool:
    """True if the user wants to create or schedule a calendar event."""
    s = message.strip().lower()
    return any(p in s for p in CALENDAR_PHRASES)


def _is_slack_request(message: str) -> bool:
    """True if the user wants to send a message to Slack."""
    s = message.strip().lower()
    return "slack" in s and any(p in s for p in SLACK_PHRASES)


def is_likely_greeting(message: str) -> bool:
    s = message.strip().lower()
    if len(s) > MAX_GREETING_LEN:
        return False
    clean = "".join(c for c in s if c.isalpha() or c.isspace()).strip()
    first = clean.split()[0] if clean else ""
    return first in GREETING_WORDS or clean in GREETING_WORDS


def _strip_json(raw: str) -> str:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```\w*\n?", "", s).strip()
        s = re.sub(r"\n?```\s*$", "", s).strip()
    return s


def _parse_structured(content: str, message: str) -> RootAgentOutput | None:
    """Parse SLM response into RootAgentOutput. Returns None if parsing fails."""
    raw = _strip_json(content or "")
    if not raw:
        return None
    # Try Pydantic parse
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    # Normalize and validate with Pydantic
    normalized = {
        "is_greeting": bool(data.get("is_greeting", False)),
        "route": (str(data.get("route", "general")).strip().lower() or "general"),
        "query_type": (str(data.get("query_type", "other")).strip().lower() or "other"),
    }
    if normalized["route"] not in ("psych", "general"):
        normalized["route"] = "general"
    qt = normalized["query_type"]
    if qt not in ("greeting", "psych", "factual", "compute", "calendar", "slack", "off_topic", "other"):
        normalized["query_type"] = "other"
    return RootAgentOutput(**normalized)


def _fallback_output(message: str) -> RootAgentOutput:
    """Deterministic fallback when structured parse fails."""
    s = message.strip().lower()
    if len(s) <= 20:
        return RootAgentOutput(is_greeting=True, route="general", query_type="greeting")
    return RootAgentOutput(is_greeting=False, route="psych", query_type="psych")


def run_router(state: AgentState) -> dict:
    """Root agent: SLM returns structured output (is_greeting, route, query_type)."""
    message = (state.get("message") or "").strip()

    if not message:
        log.info("Root agent | message empty -> route=general, query_type=greeting")
        return {"route": "general", "is_greeting": True, "query_type": "greeting"}

    prompt = ROUTER_STRUCTURED_PROMPT.format(message=message[:500])
    model = OPENROUTER_SLM_MODEL if OPENROUTER_API_KEY else None
    content = chat([{"role": "user", "content": prompt}], model=model)
    parsed = _parse_structured(content or "", message)
    if parsed is None:
        parsed = _fallback_output(message)
        log.info("Root agent | structured parse failed -> fallback: route=%s, query_type=%s", parsed.route, parsed.query_type)
    else:
        log.info("Root agent | is_greeting=%s | route=%s | query_type=%s (SLM=%s)", parsed.is_greeting, parsed.route, parsed.query_type, bool(model))

    out = {
        "route": parsed.route,
        "is_greeting": parsed.is_greeting,
        "query_type": parsed.query_type,
    }
    # Force compute when user clearly asks for current time/date so we run Python, not answer from memory
    if _is_current_time_date_request(message) and out["query_type"] == "factual":
        out["query_type"] = "compute"
        log.info("Root agent | overriding factual -> compute (current time/date request)")
    # Force calendar when user clearly wants to create/schedule an event
    if _is_calendar_request(message) and out["query_type"] == "factual":
        out["query_type"] = "calendar"
        log.info("Root agent | overriding factual -> calendar (create/schedule event)")
    # Force slack when user wants to send a message to Slack
    if _is_slack_request(message):
        out["query_type"] = "slack"
        out["route"] = "general"
        log.info("Root agent | overriding -> slack (send to Slack)")
    return out
