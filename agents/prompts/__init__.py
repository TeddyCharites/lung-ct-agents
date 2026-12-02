"""Versioned system prompts for multi-agent roles."""

from agents.prompts.v1 import (
    CRITIC_PROMPT_V1,
    GUIDELINE_PROMPT_V1,
    PROMPT_VERSION,
    SUPERVISOR_PROMPT_V1,
    WRITER_PROMPT_V1,
)

__all__ = [
    "PROMPT_VERSION",
    "SUPERVISOR_PROMPT_V1",
    "GUIDELINE_PROMPT_V1",
    "WRITER_PROMPT_V1",
    "CRITIC_PROMPT_V1",
]
