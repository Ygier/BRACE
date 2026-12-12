"""Prompt builders for evidence agents."""

from __future__ import annotations

import json
import re
from typing import Any


SENSITIVE_FIELD_NAMES = {"label", "rating", "current_rating", "target", "y"}


def _is_sensitive_field(key: Any) -> bool:
    return str(key).lower() in SENSITIVE_FIELD_NAMES


def _feedback_text(value: Any) -> str:
    try:
        numeric_value = int(value)
    except (TypeError, ValueError):
        return "unknown"
    if numeric_value == 1:
        return "liked"
    if numeric_value == 0:
        return "disliked"
    return "unknown"


def _convert_history_feedback(context: dict[str, Any]) -> dict[str, Any]:
    converted = dict(context)
    if "user_history_labels" not in converted:
        return converted

    history_items = converted.get("user_history_item_ids", [])
    history_signals = converted.get("user_history_labels", [])
    if not isinstance(history_items, list):
        history_items = []
    if not isinstance(history_signals, list):
        history_signals = []

    converted["past_preference_signal"] = [
        {"item_id": str(item_id), "feedback": _feedback_text(feedback)}
        for item_id, feedback in zip(history_items, history_signals)
    ]
    converted.pop("user_history_labels", None)
    return converted


def sanitize_context(context: Any) -> Any:
    """Remove current-sample answers while preserving safe historical feedback."""
    if isinstance(context, dict):
        prepared = _convert_history_feedback(context)
        return {
            str(key): sanitize_context(value)
            for key, value in prepared.items()
            if not _is_sensitive_field(key)
        }
    if isinstance(context, list):
        return [sanitize_context(value) for value in context]
    return context


def assert_no_forbidden_fields(prompt: str) -> None:
    """Check only explicit field-like forms, not arbitrary substrings."""
    field_patterns = [
        r'"label"\s*:',
        r"'label'\s*:",
        r"(?m)^\s*label\s*:",
        r'"rating"\s*:',
        r"'rating'\s*:",
        r"(?m)^\s*rating\s*:",
        r'"current_rating"\s*:',
        r"'current_rating'\s*:",
        r"(?m)^\s*current_rating\s*:",
        r'"target"\s*:',
        r"'target'\s*:",
        r"(?m)^\s*target\s*:",
        r'"y"\s*:',
        r"'y'\s*:",
        r"(?m)^\s*y\s*:",
    ]
    for pattern in field_patterns:
        if re.search(pattern, prompt):
            raise ValueError(f"Forbidden field form found in agent prompt: {pattern}")


def _json_block(data: Any) -> str:
    return json.dumps(sanitize_context(data), ensure_ascii=False, sort_keys=True)


def _finalize_prompt(prompt: str) -> str:
    assert_no_forbidden_fields(prompt)
    return prompt


OUTPUT_RULES = """
Rules: JSON only. No markdown. Do not output final CTR. Use only prompt evidence.
Keep 1-5 evidence separate from 0-1 route features. The reason must match the numbers and cite concrete evidence, not just repeat a rubric phrase.
""".strip()


def build_short_term_prompt(sample_context: dict[str, Any]) -> str:
    context = sanitize_context(sample_context)
    prompt = f"""
AGENT_KIND=short_term
Role: Short-term Preference Evidence Agent.
Judge recent intent for this exact (user, candidate item) sample.
Use recent liked/disliked signals and candidate attributes. Recent evidence has priority over demographics.

Recent context:
{_json_block(context.get("recent_history", []))}

Preference signals:
{_json_block(context.get("past_preference_signal", []))}

Candidate item:
{_json_block(context.get("candidate_item", {}))}

Return schema:
{{
  "short_term_match": 1-5,
  "support": "support | oppose | neutral",
  "confidence": 0.0-1.0,
  "reason": "one concrete sentence"
}}

Scale: Use the full 1-5 scale. Do not be overly positive or overly conservative.
For short_term_match: give 4-5 when the candidate clearly matches recent liked items or genres; give 3 when recent evidence is weak, sparse, or mixed; give 1-2 when recent disliked evidence clearly dominates.
Map support from the score: 1-2 oppose, 3 neutral, 4-5 support.

{OUTPUT_RULES}
""".strip()
    return _finalize_prompt(prompt)


def build_long_term_prompt(sample_context: dict[str, Any]) -> str:
    context = sanitize_context(sample_context)
    prompt = f"""
AGENT_KIND=long_term
Role: Long-term Preference Evidence Agent.
Judge stable preference alignment for this exact sample.
Use historical liked/disliked genres and history length. The candidate's genres are evidence to compare against user history, not a user preference by themselves.

Long-term user context:
{_json_block(context.get("long_term_summary", {}))}

Historical genre preference:
{_json_block(context.get("historical_genre_preference", context.get("genre_distribution", {})))}

Candidate item:
{_json_block(context.get("candidate_item", {}))}

Return schema:
{{
  "long_term_match": 1-5,
  "preference_alignment": "low | medium | high",
  "risk": "low | medium | high",
  "confidence": 0.0-1.0,
  "reason": "one concrete sentence"
}}

Scale: Use the full 1-5 scale. Do not be overly positive or overly conservative.
For long_term_match: give 4-5 when liked long-term genres clearly dominate disliked evidence; give 3 when long-term preference is mixed or uncertain; give 1-2 when disliked long-term evidence clearly dominates.
Map alignment from score: 1-2 low, 3 medium, 4-5 high. Risk is high for sparse history or disliked-genre overlap, low for clean repeated alignment.

{OUTPUT_RULES}
""".strip()
    return _finalize_prompt(prompt)


def build_collaborative_path_prompt(sample_context: dict[str, Any]) -> str:
    context = sanitize_context(sample_context)
    prompt = f"""
AGENT_KIND=collaborative_path
Role: Collaborative Path Evidence Agent.
Judge whether CF paths support or oppose the candidate for this exact sample.
support_type is directional; path_score magnitude is strength, not probability. Convert the 0-1 path_features.path_conflict ratio into a 1-5 conflict judgment.

Candidate item:
{_json_block(context.get("candidate_item", {}))}

One-hop item paths:
{_json_block(context.get("item_paths", []))}

User-based paths:
{_json_block(context.get("user_paths", []))}

Multi-hop paths:
{_json_block(context.get("multi_hop_paths", []))}

Path feature summary:
{_json_block(context.get("path_features", {}))}

Return schema:
{{
  "collaborative_support": 1-5,
  "path_reliability": 1-5,
  "path_conflict": 1-5,
  "confidence": 0.0-1.0,
  "reason": "one concrete sentence"
}}

Support scale: Use the full 1-5 scale. Do not be overly positive or overly conservative.
For collaborative_support: give 4-5 when support paths clearly dominate conflict paths in count or strength; give 3 when support and conflict are balanced or weak; give 1-2 when conflict paths clearly dominate.
Reliability scale: 1 few/weak paths, 3 usable mixed/moderate paths, 5 many consistent strong paths.
Conflict scale: 1 no conflict, 3 balanced conflict, 5 dominant severe conflict.
Constraints: all support paths -> path_conflict=1; conflict-dominant -> collaborative_support<=2 and path_conflict>=4; support-dominant -> collaborative_support>=4.

{OUTPUT_RULES}
""".strip()
    return _finalize_prompt(prompt)
