"""LangGraph DAG: router -> psych path (orchestrator->emotion->memory->psych_response) or general path (general_response)."""
from pyprojroot import here

root_dir = here()

from langgraph.graph import StateGraph, START, END
from app.agent.state import AgentState
from app.agent.router import run_router
from app.agent.orchestrator import run_orchestrator
from app.agent.nodes import (
    analyze_emotion,
    retrieve_memory,
    generate_psych_response,
    generate_general_response,
)


def _route_after_router(state: AgentState) -> str:
    """Return next node name: 'orchestrator' for psych path, 'general_response' for general."""
    route = (state.get("route") or "psych").strip().lower()
    if route == "general":
        return "general_response"
    return "orchestrator"


def create_app():
    graph = StateGraph(AgentState)
    graph.add_node("router", run_router)
    graph.add_node("orchestrator", run_orchestrator)
    graph.add_node("emotion", analyze_emotion)
    graph.add_node("memory", retrieve_memory)
    graph.add_node("psych_response", generate_psych_response)
    graph.add_node("general_response", generate_general_response)

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", _route_after_router, {"orchestrator": "orchestrator", "general_response": "general_response"})
    graph.add_edge("orchestrator", "emotion")
    graph.add_edge("emotion", "memory")
    graph.add_edge("memory", "psych_response")
    graph.add_edge("psych_response", END)
    graph.add_edge("general_response", END)
    return graph.compile()
