"""Structured output schemas for the root agent (router)."""
from typing import Literal

from pydantic import BaseModel, Field


# Query types the root agent can assign
QueryType = Literal[
    "greeting",   # hi, hello, hey (no substantive content)
    "psych",      # emotions, stress, well-being, seeking support
    "factual",    # general knowledge, math, definitions (not emotional)
    "compute",    # calculation, today's date, run/evaluate code
    "calendar",   # create/schedule a calendar event
    "slack",      # send a message to Slack
    "off_topic",  # small talk, unrelated
    "other",
]

RouteType = Literal["psych", "general"]


class RootAgentOutput(BaseModel):
    """Structured output from the root agent: greeting vs query, and query type."""

    is_greeting: bool = Field(
        description="True if the message is only a greeting (e.g. hi, hello) with no substantive content."
    )
    route: RouteType = Field(
        description="psych = needs psychological/emotional guidance path; general = greeting, factual, or off-topic."
    )
    query_type: QueryType = Field(
        description="greeting | psych | factual | off_topic | other"
    )


# JSON schema for the prompt (so the LLM knows exact shape)
ROOT_AGENT_SCHEMA = RootAgentOutput.model_json_schema()
