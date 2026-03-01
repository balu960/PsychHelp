"""Multi-level orchestrator: decides whether to run emotion analysis and vector retrieval."""
from pyprojroot import here

root_dir = here()

import json
import logging
import re
from app.agent.state import AgentState
from app.llm.chat import chat
from app.memory.sql import get_sql_memory

log = logging.getLogger("app.agent.orchestrator")

ORCHESTRATOR_PROMPT = """You are a decision-making agent for a psychological assistant. Based on the user message and conversation history, decide:

1. analyze_emotion: Set to true if the message expresses emotions, discusses personal challenges, or invites emotional support. Set to false for simple greetings, pure factual questions, or casual small talk that doesn't indicate emotional needs.

2. use_vector_retrieval: Set to true if the message might benefit from historical context (references past topics, shows continuity needs, or is about ongoing issues). Set to false for first interactions, very brief exchanges, or when the current context is sufficient.

Consider the conversation history length to gauge if this is an established relationship.

Reply with ONLY a JSON object (no markdown): {"analyze_emotion": true/false, "use_vector_retrieval": true/false}

User message:
---
{message}
---
Prior conversation turns: {recent_count}
"""


async def run_orchestrator(state: AgentState) -> dict:
    message = (state.get("message") or "").strip()
    user_id = state.get("user_id") or "default"
    session_id = state.get("session_id")

    # Fast path: no message -> minimal work
    if not message:
        log.info("Orchestrator | message empty -> analyze_emotion=false, use_vector_retrieval=false")
        return {"analyze_emotion": False, "use_vector_retrieval": False}

    # Fast path: very short / greeting-like -> skip emotion LLM and vector (only psych path runs this)
    from app.agent.router import is_likely_greeting
    if len(message) <= 20 or is_likely_greeting(message):
        log.info("Orchestrator | short/greeting -> analyze_emotion=false, use_vector_retrieval=false")
        return {"analyze_emotion": False, "use_vector_retrieval": False}

    recent = await get_sql_memory(user_id, session_id=session_id, last_n=20)
    recent_count = len(recent)

    prompt = ORCHESTRATOR_PROMPT.format(message=message[:500], recent_count=recent_count)
    try:
        content = chat([{"role": "user", "content": prompt}])
        content = (content or "").strip()
        if content.startswith("```"):
            content = re.sub(r"^```\w*\n?", "", content).strip()
            content = re.sub(r"\n?```\s*$", "", content).strip()
        data = json.loads(content)
        analyze_emotion = bool(data.get("analyze_emotion", True))
        use_vector_retrieval = bool(data.get("use_vector_retrieval", True))
    except (json.JSONDecodeError, TypeError, ValueError, KeyError) as e:
        log.warning("Orchestrator | parse failed, using defaults: %s", e)
        analyze_emotion = True
        use_vector_retrieval = True

    log.info("Orchestrator | recent_count=%d | analyze_emotion=%s | use_vector_retrieval=%s", recent_count, analyze_emotion, use_vector_retrieval)
    return {"analyze_emotion": analyze_emotion, "use_vector_retrieval": use_vector_retrieval}
