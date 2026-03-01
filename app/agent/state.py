"""LangGraph state for the psychological assistant."""
from typing import TypedDict


# Route set by router node: "psych" | "general"
# query_type: "greeting" | "psych" | "factual" | "off_topic" | "other"
class AgentState(TypedDict, total=False):
    user_id: str
    session_id: str | None
    message: str
    # Root agent structured output
    route: str
    is_greeting: bool
    query_type: str
    # Orchestrator decisions (set by orchestrator node)
    analyze_emotion: bool
    use_vector_retrieval: bool
    # From emotion node
    emotion: str
    emotion_intensity: float
    possible_cause: str
    # From memory node (unified memory)
    retrieved_memory: str
    recent_turns: list[dict]
    working_memory: list[dict]
    episodic_memory: list[str]
    # From response node
    response: str
