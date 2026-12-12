"""Canonical BRACE router actions and action-to-score mapping."""

from __future__ import annotations

ACTIONS = ["base_only", "light_agent", "full_agent"]

ACTION_TO_SCORE_COLUMN = {
    "base_only": "score_base",
    "light_agent": "score_light",
    "full_agent": "score_full",
}

ACTION_TO_CANDIDATE_OUTPUT = {
    "base_only": '{"route_action":"base_only"}',
    "light_agent": '{"route_action":"light_agent"}',
    "full_agent": '{"route_action":"full_agent"}',
}


def validate_action(action: str) -> str:
    """Return a canonical action or raise a clear error."""
    if action not in ACTIONS:
        raise ValueError(f"Unknown BRACE router action: {action!r}. Expected one of {ACTIONS}.")
    return action
