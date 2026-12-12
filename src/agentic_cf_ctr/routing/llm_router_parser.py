"""Parse BRACE LLM Router JSON outputs."""

from __future__ import annotations

import json
import re
from typing import Any

from agentic_cf_ctr.routing.actions import ACTIONS


def parse_router_output(raw_output: str) -> dict[str, Any]:
    """Parse a generated router response into a safe action record.

    The expected format is JSON, for example ``{"route_action":"light_agent"}``.
    The parser is deliberately tolerant for inference logs: it also accepts a
    JSON object embedded in surrounding text and falls back to direct action-name
    matching. Invalid outputs map to ``base_only`` with ``parse_success=False``.
    """
    text = str(raw_output or "").strip()
    parsed: dict[str, Any] | None = None
    error_type: str | None = None

    try:
        value = json.loads(text)
        if isinstance(value, dict):
            parsed = value
        else:
            error_type = "json_not_object"
    except json.JSONDecodeError:
        match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
        if match:
            try:
                value = json.loads(match.group(0))
                if isinstance(value, dict):
                    parsed = value
                else:
                    error_type = "json_not_object"
            except json.JSONDecodeError:
                error_type = "json_parse_error"
        else:
            error_type = "json_parse_error"

    route_action: str | None = None
    confidence: float | None = None
    reason = ""
    if parsed is not None:
        action_value = parsed.get("route_action")
        if isinstance(action_value, str):
            route_action = action_value.strip()
        try:
            if parsed.get("confidence") is not None:
                confidence = float(parsed.get("confidence"))
        except (TypeError, ValueError):
            confidence = None
        reason = str(parsed.get("reason", ""))

    if route_action not in ACTIONS:
        match = re.search(r"\b(base_only|light_agent|full_agent)\b", text)
        if match:
            route_action = match.group(1)
            error_type = None
        else:
            return {
                "route_action": "base_only",
                "confidence": confidence,
                "reason": reason,
                "raw_output": raw_output,
                "parse_success": False,
                "error_type": error_type or "invalid_action",
            }

    return {
        "route_action": route_action,
        "confidence": confidence,
        "reason": reason,
        "raw_output": raw_output,
        "parse_success": True,
        "error_type": None,
    }
