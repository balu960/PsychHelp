"""Extract episodic facts from user message (e.g. name, preferences) using SLM + rule fallback."""
from pyprojroot import here

root_dir = here()

import re
import logging
from app.llm.chat import chat
from app.config import OPENROUTER_API_KEY, OPENROUTER_SLM_MODEL

log = logging.getLogger("app.memory.episodic_extract")

EXTRACT_PROMPT = """From the user message below, extract 0-5 important factual statements about the user that would be valuable to remember for future conversations. Include:

- Personal details (name, age, location, background)
- Preferences, interests, or dislikes
- Important life circumstances or experiences
- Goals, plans, or decisions mentioned
- Emotional states or personality traits described
- Any other specific facts that define who they are

Format each fact as a clear, concise statement like:
"User's name is [name]"
"User works as a [profession]"
"User enjoys [activity]"
"User is experiencing [situation]"

Only extract clear, factual information. If there are no meaningful facts to extract, output exactly: NOTHING

User message:
---
{message}
---"""

# Fallback: detect "my name is X", "call me X" so we always store name (no "I am" to avoid "I am fine")
NAME_PATTERNS = [
    re.compile(r"\bmy\s+name\s+is\s+(.+?)(?:\.|!|\?|$)", re.I),
    re.compile(r"\bcall\s+me\s+(.+?)(?:\.|!|\?|,|$)", re.I),
]


def _rule_based_facts(message: str) -> list[str]:
    """Extract obvious facts (e.g. name) without LLM."""
    facts = []
    for pat in NAME_PATTERNS:
        m = pat.search(message)
        if m:
            name = m.group(1).strip()
            if len(name) >= 2 and len(name) <= 100:
                facts.append(f"User's name is {name}")
                break
    return facts


def extract_episodic_facts(user_message: str) -> list[str]:
    """Return list of episodic fact strings to store, or empty list."""
    message = (user_message or "").strip()
    if not message or len(message) < 3:
        return []

    # Rule-based first so "my name is Balaji" is always stored
    rule_facts = _rule_based_facts(message)

    prompt = EXTRACT_PROMPT.format(message=message[:500])
    model = OPENROUTER_SLM_MODEL if OPENROUTER_API_KEY else None
    llm_facts = []
    try:
        content = chat([{"role": "user", "content": prompt}], model=model)
    except Exception as e:
        log.debug("Episodic extract failed: %s", e)
    else:
        raw = (content or "").strip()
        if raw and "NOTHING" not in raw.upper():
            for line in raw.splitlines():
                line = line.strip().lstrip("-*0123456789. ")
                if len(line) > 10 and ("user" in line.lower() or "name" in line.lower() or "is" in line):
                    llm_facts.append(line[:500])

    # Combine; avoid duplicates (e.g. rule "User's name is X" and LLM same)
    seen = set()
    out = []
    for f in rule_facts + llm_facts:
        key = f.lower().strip()
        if key not in seen:
            seen.add(key)
            out.append(f)
    result = out[:5]
    if result:
        log.info("Episodic extract | message_len=%d | facts=%d | sample=%s", len(message), len(result), result[0][:60])
    return result
