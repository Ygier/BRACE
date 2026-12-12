"""Robust parsers for LLM agent JSON outputs."""

from __future__ import annotations

import json
import re
from statistics import mean
from typing import Any


VALID_DECISIONS = {"increase_base_score", "decrease_base_score", "keep_base_score"}
CONFLICT_LABELS = {
    1: "no conflict",
    2: "weak conflict",
    3: "moderate conflict",
    4: "strong conflict",
    5: "severe conflict",
}


def _clip_float(value: Any, min_value: float, max_value: float, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return float(min(max(number, min_value), max_value))


def _clip_int(value: Any, min_value: int, max_value: int, default: int) -> int:
    try:
        number = int(round(float(value)))
    except (TypeError, ValueError):
        number = default
    return int(min(max(number, min_value), max_value))


def _choice(value: Any, allowed: set[str], default: str) -> str:
    text = str(value) if value is not None else default
    return text if text in allowed else default


def _as_int(value: Any, default: int = 3) -> int:
    return _clip_int(value, 1, 5, default)


def _as_float(value: Any, default: float = 0.0) -> float:
    return _clip_float(value, 0.0, 1.0, default)


def _to_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def extract_json_from_text(text: str) -> dict[str, Any]:
    """Extract the first JSON object from text or a markdown code block."""
    if not isinstance(text, str):
        raise ValueError("LLM output must be text.")
    code_block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if code_block:
        return json.loads(code_block.group(1))

    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object found.")
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : index + 1])
    raise ValueError("JSON object is not balanced.")


def fallback_short_term_evidence() -> dict[str, Any]:
    return {"short_term_match": 3, "support": "neutral", "confidence": 0.0, "reason": "Fallback short-term evidence."}


def fallback_long_term_evidence() -> dict[str, Any]:
    return {"long_term_match": 3, "preference_alignment": "medium", "risk": "medium", "confidence": 0.0, "reason": "Fallback long-term evidence."}


def fallback_collaborative_evidence() -> dict[str, Any]:
    return {"collaborative_support": 3, "path_reliability": 1, "path_conflict": 3, "confidence": 0.0, "reason": "Fallback collaborative path evidence."}


def fallback_ces_evidence() -> dict[str, Any]:
    return {
        "agent_click_tendency": 0.5,
        "short_term_match": 3,
        "long_term_match": 3,
        "collaborative_support": 3,
        "conflict_level": 3,
        "confidence": 0.0,
        "decision": "keep_base_score",
        "reason": "Fallback feature-construction evidence.",
    }


def _candidate_text(sample_context: dict[str, Any] | None) -> str:
    candidate = (sample_context or {}).get("candidate_item", {})
    title = candidate.get("candidate_title") or candidate.get("title") or "the candidate item"
    genres = candidate.get("candidate_genres") or []
    genre_text = "/".join(str(genre) for genre in _to_list(genres) if str(genre))
    year = candidate.get("candidate_year")
    parts = [f"'{title}'"]
    if genre_text:
        parts.append(f"({genre_text})")
    if year not in (None, ""):
        parts.append(f"from {year}")
    return " ".join(parts)


def _path_summary(paths: list[dict[str, Any]], support_type: str) -> str:
    selected = [path for path in paths if path.get("support_type") == support_type]
    if not selected:
        return f"no {support_type} paths selected"
    snippets = []
    for path in selected[:2]:
        description = path.get("description") or " -> ".join(str(node) for node in path.get("nodes", []))
        score = path.get("path_score", 0.0)
        snippets.append(f"{description} (score={float(score):.3f})")
    return "; ".join(snippets)


def _all_paths(sample_context: dict[str, Any] | None) -> list[dict[str, Any]]:
    context = sample_context or {}
    return (
        list(context.get("item_paths", []))
        + list(context.get("user_paths", []))
        + list(context.get("multi_hop_paths", []))
    )


def _path_conflict_ratio(sample_context: dict[str, Any] | None) -> float:
    path_features = (sample_context or {}).get("path_features", {})
    return _as_float(path_features.get("path_conflict"), 0.0)


def _derive_conflict_level(
    evidence: dict[str, Any],
    short_term: dict[str, Any] | None,
    long_term: dict[str, Any] | None,
    collaborative: dict[str, Any] | None,
    sample_context: dict[str, Any] | None,
) -> int:
    level = _as_int(evidence.get("conflict_level"), 3)
    short_score = _as_int((short_term or evidence).get("short_term_match"), _as_int(evidence.get("short_term_match"), 3))
    long_score = _as_int((long_term or evidence).get("long_term_match"), _as_int(evidence.get("long_term_match"), 3))
    collab_score = _as_int((collaborative or evidence).get("collaborative_support"), _as_int(evidence.get("collaborative_support"), 3))
    path_conflict = _as_int((collaborative or {}).get("path_conflict"), level)
    path_reliability = _as_int((collaborative or {}).get("path_reliability"), 1)
    ratio = _path_conflict_ratio(sample_context)

    positive_count = sum(score >= 4 for score in (short_score, long_score, collab_score))
    negative_count = sum(score <= 2 for score in (short_score, long_score, collab_score))

    if ratio >= 0.75 or path_conflict >= 5:
        level = max(level, 5 if path_conflict >= 5 else 4)
    elif ratio >= 0.4 or path_conflict >= 3:
        level = max(level, 3)
    elif ratio > 0.0 or path_conflict == 2:
        level = max(level, 2)

    if positive_count > 0 and negative_count > 0:
        level = max(level, 3)
    if collab_score <= 2 and path_reliability >= 3 and path_conflict >= 4:
        level = max(level, 4)
    if positive_count == 3 and negative_count == 0 and ratio == 0.0 and path_conflict <= 1:
        level = min(level, 1)
    return _clip_int(level, 1, 5, 3)


def _decide_ces(
    evidence: dict[str, Any],
    short_term: dict[str, Any] | None,
    long_term: dict[str, Any] | None,
    collaborative: dict[str, Any] | None,
    sample_context: dict[str, Any] | None,
) -> tuple[str, float, float, int, str]:
    short_score = _as_int(evidence.get("short_term_match"), 3)
    long_score = _as_int(evidence.get("long_term_match"), 3)
    collab_score = _as_int(evidence.get("collaborative_support"), 3)
    conflict_level = _derive_conflict_level(evidence, short_term, long_term, collaborative, sample_context)
    path_reliability = _as_int((collaborative or {}).get("path_reliability"), 1)
    path_conflict = _as_int((collaborative or {}).get("path_conflict"), conflict_level)
    ratio = _path_conflict_ratio(sample_context)
    upstream_confidence = mean(
        [
            _as_float((short_term or {}).get("confidence"), 0.0),
            _as_float((long_term or {}).get("confidence"), 0.0),
            _as_float((collaborative or {}).get("confidence"), 0.0),
            _as_float(evidence.get("confidence"), 0.0),
        ]
    )

    strong_decrease = (
        conflict_level >= 4
        or (short_score <= 2 and collab_score <= 2)
        or (long_score <= 2 and collab_score <= 2)
        or (collab_score <= 2 and path_reliability >= 3 and path_conflict >= 4)
        or (short_score <= 2 and ratio >= 0.5)
    )
    strict_increase = (
        short_score >= 4
        and long_score >= 4
        and collab_score >= 4
        and conflict_level <= 2
    )
    mild_increase = (
        short_score == 5
        and long_score == 5
        and collab_score >= 3
        and conflict_level <= 3
        and not (ratio >= 0.4 and collab_score <= 3)
    )

    if strong_decrease:
        decision = "decrease_base_score"
        if conflict_level >= 5 or (short_score <= 2 and long_score <= 2 and collab_score <= 2):
            tendency = 0.18 + 0.10 * (1.0 - upstream_confidence)
            reason_tag = "strong decrease"
        else:
            tendency = 0.32 + 0.10 * (1.0 - upstream_confidence)
            reason_tag = "mild decrease"
    elif strict_increase:
        confidence_for_gate = 0.80 + 0.12 * upstream_confidence
        if confidence_for_gate >= 0.7:
            decision = "increase_base_score"
            tendency = 0.76 + 0.12 * upstream_confidence
            reason_tag = "strong increase"
        else:
            decision = "keep_base_score"
            tendency = 0.50 + 0.08 * upstream_confidence
            reason_tag = "keep"
    elif mild_increase:
        decision = "increase_base_score"
        tendency = 0.62 + 0.10 * upstream_confidence
        reason_tag = "mild increase"
    else:
        decision = "keep_base_score"
        tendency = 0.48 + 0.10 * upstream_confidence
        reason_tag = "keep"

    if decision == "increase_base_score":
        if reason_tag == "strong increase":
            confidence = 0.80 + 0.15 * upstream_confidence
        else:
            confidence = 0.60 + 0.15 * upstream_confidence
    elif decision == "decrease_base_score":
        confidence = 0.55 + 0.25 * upstream_confidence if reason_tag == "mild decrease" else 0.70 + 0.20 * upstream_confidence
    else:
        if conflict_level >= 3 or ratio >= 0.4:
            confidence = 0.40 + 0.20 * upstream_confidence
        else:
            confidence = 0.45 + 0.15 * upstream_confidence

    return (
        decision,
        _clip_float(tendency, 0.0, 1.0, 0.5),
        _clip_float(confidence, 0.0, 1.0, 0.0),
        conflict_level,
        reason_tag,
    )


def _format_ces_reason(
    evidence: dict[str, Any],
    short_term: dict[str, Any] | None,
    long_term: dict[str, Any] | None,
    collaborative: dict[str, Any] | None,
    sample_context: dict[str, Any] | None,
    reason_tag: str,
) -> str:
    candidate = _candidate_text(sample_context)
    short_score = _as_int((short_term or evidence).get("short_term_match"), _as_int(evidence.get("short_term_match"), 3))
    long_score = _as_int((long_term or evidence).get("long_term_match"), _as_int(evidence.get("long_term_match"), 3))
    collab_score = _as_int((collaborative or evidence).get("collaborative_support"), _as_int(evidence.get("collaborative_support"), 3))
    preference = "positive" if short_score >= 4 and long_score >= 4 else "negative" if short_score <= 2 and long_score <= 2 else "mixed"
    cf_text = "supportive" if collab_score >= 4 else "conflicting" if collab_score <= 2 else "mixed"
    decision_text = {
        "increase_base_score": "increases",
        "decrease_base_score": "decreases",
        "keep_base_score": "keeps",
    }.get(str(evidence.get("decision")), "keeps")
    return _ces_clip_reason(
        f"{candidate} has {preference} preference evidence and {cf_text} CF evidence. "
        f"Feature construction {decision_text} the base score because evidence is {reason_tag}."
    )


def normalize_ces_evidence(
    evidence: dict[str, Any],
    *,
    sample_context: dict[str, Any] | None = None,
    short_term: dict[str, Any] | None = None,
    long_term: dict[str, Any] | None = None,
    collaborative: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Align feature-construction fields with project decision semantics."""
    normalized = {
        "agent_click_tendency": _as_float(evidence.get("agent_click_tendency"), 0.5),
        "short_term_match": _as_int(evidence.get("short_term_match"), _as_int((short_term or {}).get("short_term_match"), 3)),
        "long_term_match": _as_int(evidence.get("long_term_match"), _as_int((long_term or {}).get("long_term_match"), 3)),
        "collaborative_support": _as_int(evidence.get("collaborative_support"), _as_int((collaborative or {}).get("collaborative_support"), 3)),
        "conflict_level": _as_int(evidence.get("conflict_level"), 3),
        "confidence": _as_float(evidence.get("confidence"), 0.0),
        "decision": _choice(evidence.get("decision"), VALID_DECISIONS, "keep_base_score"),
        "reason": str(evidence.get("reason", "")),
    }
    decision, tendency, confidence, conflict_level, reason_tag = _decide_ces(
        normalized,
        short_term=short_term,
        long_term=long_term,
        collaborative=collaborative,
        sample_context=sample_context,
    )
    normalized["decision"] = decision
    normalized["agent_click_tendency"] = tendency
    normalized["confidence"] = confidence
    normalized["conflict_level"] = conflict_level
    normalized["reason"] = _format_ces_reason(
        normalized,
        short_term=short_term,
        long_term=long_term,
        collaborative=collaborative,
        sample_context=sample_context,
        reason_tag=reason_tag,
    )
    return normalized


def default_agent_evidence_for_unused_agent(sample_id: str) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "agent_used": 0,
        "agent_click_tendency": 0.5,
        "short_term_match": 0,
        "long_term_match": 0,
        "collaborative_support": 0,
        "conflict_level": 0,
        "confidence": 0.0,
        "decision": "keep_base_score",
        "reason": "Agent not used for this sample.",
    }


def parse_short_term_output(text: str) -> dict[str, Any]:
    try:
        data = extract_json_from_text(text)
    except Exception:
        return fallback_short_term_evidence()
    fallback = fallback_short_term_evidence()
    return {
        "short_term_match": _clip_int(data.get("short_term_match"), 1, 5, fallback["short_term_match"]),
        "support": _choice(data.get("support"), {"support", "oppose", "neutral"}, fallback["support"]),
        "confidence": _clip_float(data.get("confidence"), 0.0, 1.0, fallback["confidence"]),
        "reason": str(data.get("reason", fallback["reason"])),
    }


def parse_long_term_output(text: str) -> dict[str, Any]:
    try:
        data = extract_json_from_text(text)
    except Exception:
        return fallback_long_term_evidence()
    fallback = fallback_long_term_evidence()
    return {
        "long_term_match": _clip_int(data.get("long_term_match"), 1, 5, fallback["long_term_match"]),
        "preference_alignment": _choice(data.get("preference_alignment"), {"low", "medium", "high"}, fallback["preference_alignment"]),
        "risk": _choice(data.get("risk"), {"low", "medium", "high"}, fallback["risk"]),
        "confidence": _clip_float(data.get("confidence"), 0.0, 1.0, fallback["confidence"]),
        "reason": str(data.get("reason", fallback["reason"])),
    }


def parse_collaborative_output(text: str) -> dict[str, Any]:
    try:
        data = extract_json_from_text(text)
    except Exception:
        return fallback_collaborative_evidence()
    fallback = fallback_collaborative_evidence()
    return {
        "collaborative_support": _clip_int(data.get("collaborative_support"), 1, 5, fallback["collaborative_support"]),
        "path_reliability": _clip_int(data.get("path_reliability"), 1, 5, fallback["path_reliability"]),
        "path_conflict": _clip_int(data.get("path_conflict"), 1, 5, fallback["path_conflict"]),
        "confidence": _clip_float(data.get("confidence"), 0.0, 1.0, fallback["confidence"]),
        "reason": str(data.get("reason", fallback["reason"])),
    }


def parse_ces_output_strict(
    text: str,
    *,
    sample_context: dict[str, Any] | None = None,
    short_term: dict[str, Any] | None = None,
    long_term: dict[str, Any] | None = None,
    collaborative: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Parse feature-construction output and raise when no JSON object is available."""
    data = extract_json_from_text(text)
    fallback = fallback_ces_evidence()
    parsed = {
        "agent_click_tendency": _clip_float(data.get("agent_click_tendency"), 0.0, 1.0, fallback["agent_click_tendency"]),
        "short_term_match": _clip_int(data.get("short_term_match"), 1, 5, fallback["short_term_match"]),
        "long_term_match": _clip_int(data.get("long_term_match"), 1, 5, fallback["long_term_match"]),
        "collaborative_support": _clip_int(data.get("collaborative_support"), 1, 5, fallback["collaborative_support"]),
        "conflict_level": _clip_int(data.get("conflict_level"), 1, 5, fallback["conflict_level"]),
        "confidence": _clip_float(data.get("confidence"), 0.0, 1.0, fallback["confidence"]),
        "decision": _choice(data.get("decision"), VALID_DECISIONS, fallback["decision"]),
        "reason": str(data.get("reason", fallback["reason"])),
    }
    if sample_context is None and short_term is None and long_term is None and collaborative is None:
        return parsed
    return normalize_ces_evidence(
        parsed,
        sample_context=sample_context,
        short_term=short_term,
        long_term=long_term,
        collaborative=collaborative,
    )


def parse_ces_output(
    text: str,
    *,
    sample_context: dict[str, Any] | None = None,
    short_term: dict[str, Any] | None = None,
    long_term: dict[str, Any] | None = None,
    collaborative: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        return parse_ces_output_strict(
            text,
            sample_context=sample_context,
            short_term=short_term,
            long_term=long_term,
            collaborative=collaborative,
        )
    except Exception:
        return fallback_ces_evidence()


# Feature-construction post-processing. These definitions intentionally override
# the earlier helpers while preserving the public parser API used by tests/runner.
FALLBACK_CES_REASON = "Agent evidence unavailable; feature construction keeps the base score."


def fallback_ces_evidence() -> dict[str, Any]:
    return {
        "agent_click_tendency": 0.5,
        "short_term_match": 3,
        "long_term_match": 3,
        "collaborative_support": 3,
        "conflict_level": 3,
        "confidence": 0.0,
        "decision": "keep_base_score",
        "reason": FALLBACK_CES_REASON,
    }


def _ces_paths(sample_context: dict[str, Any] | None) -> list[dict[str, Any]]:
    return _all_paths(sample_context)


def _ces_path_strengths(sample_context: dict[str, Any] | None) -> tuple[float, float]:
    support_strength = 0.0
    conflict_strength = 0.0
    for path in _ces_paths(sample_context):
        strength = abs(float(path.get("path_score", 0.0) or 0.0))
        if path.get("support_type") == "support":
            support_strength += strength
        elif path.get("support_type") == "conflict":
            conflict_strength += strength
    return support_strength, conflict_strength


def _ces_top_paths(sample_context: dict[str, Any] | None, support_type: str, limit: int = 3) -> list[dict[str, Any]]:
    paths = [
        path for path in _ces_paths(sample_context)
        if path.get("support_type") == support_type
    ]
    return sorted(paths, key=lambda path: -abs(float(path.get("path_score", 0.0) or 0.0)))[:limit]


def _ces_path_counts(sample_context: dict[str, Any] | None) -> tuple[int, int, int]:
    features = (sample_context or {}).get("path_features", {})
    paths = _ces_paths(sample_context)
    path_count = int(features.get("path_count", len(paths)) or 0)
    support_count = int(
        features.get(
            "support_path_count",
            sum(1 for path in paths if path.get("support_type") == "support"),
        )
        or 0
    )
    conflict_count = int(
        features.get(
            "conflict_path_count",
            sum(1 for path in paths if path.get("support_type") == "conflict"),
        )
        or 0
    )
    return path_count, support_count, conflict_count


def _ces_candidate_title(sample_context: dict[str, Any] | None) -> str:
    candidate = (sample_context or {}).get("candidate_item", {})
    return str(candidate.get("candidate_title") or candidate.get("title") or "Candidate item")


def _ces_path_conflict_level(sample_context: dict[str, Any] | None) -> int:
    ratio = _path_conflict_ratio(sample_context)
    path_count, _, conflict_count = _ces_path_counts(sample_context)
    support_strength, conflict_strength = _ces_path_strengths(sample_context)
    if path_count <= 0 or conflict_count <= 0 or conflict_strength <= 0.0 or ratio <= 0.0:
        return 1
    if ratio > 0.60 or conflict_strength > 1.5 * max(support_strength, 1e-6):
        return 5
    if ratio > 0.30:
        return 4 if conflict_strength >= support_strength else 3
    if ratio > 0.20:
        return 3
    return 2


def _ces_evidence_disagreement_level(short_score: int, long_score: int, collab_score: int) -> int:
    scores = [short_score, long_score, collab_score]
    positive_count = sum(score >= 4 for score in scores)
    negative_count = sum(score <= 2 for score in scores)
    spread = max(scores) - min(scores)
    if positive_count and negative_count:
        return 4 if spread >= 3 else 3
    if spread >= 3:
        return 4
    if spread == 2:
        return 3
    if spread == 1 and (positive_count or negative_count):
        return 2
    return 1


def _ces_has_fallback(*evidence_parts: dict[str, Any] | None) -> bool:
    for part in evidence_parts:
        if not part:
            continue
        reason = str(part.get("reason", "")).lower()
        if part.get("fallback_used") is True:
            return True
        if reason.startswith("fallback") or "agent failure fallback" in reason:
            return True
        if "cuda out of memory" in reason or "traceback" in reason:
            return True
    return False


def _ces_preference_label(short_score: int, long_score: int) -> str:
    if short_score >= 4 and long_score >= 4:
        return "positive"
    if short_score <= 2 and long_score <= 2:
        return "negative"
    return "mixed"


def _ces_cf_label(
    collab_score: int,
    sample_context: dict[str, Any] | None,
    path_conflict_level: int,
) -> str:
    ratio = _path_conflict_ratio(sample_context)
    path_count, support_count, conflict_count = _ces_path_counts(sample_context)
    support_strength, conflict_strength = _ces_path_strengths(sample_context)
    if path_count <= 0:
        return "limited"
    if ratio > 0.30:
        return "conflicting" if conflict_strength > support_strength else "mixed"
    if conflict_count > 0 or path_conflict_level >= 3 or collab_score == 3:
        return "mixed"
    if collab_score >= 4 and support_count > 0:
        return "supportive"
    if collab_score <= 2:
        return "conflicting"
    return "limited"


def _ces_clip_reason(reason: str, limit: int = 350) -> str:
    clean = " ".join(str(reason).replace("\n", " ").split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "."


def _ces_reason(
    *,
    title: str,
    preference_label: str,
    cf_label: str,
    decision: str,
    path_conflict_ratio: float,
    evidence_disagreement_level: int,
) -> str:
    decision_text = {
        "increase_base_score": "increases the base score",
        "decrease_base_score": "decreases the base score",
        "keep_base_score": "keeps the base score",
    }[decision]
    if path_conflict_ratio > 0.30:
        conflict_source = f"CF paths are {cf_label} with selected support and conflict."
    elif path_conflict_ratio == 0.0 and evidence_disagreement_level >= 3:
        conflict_source = "CF paths are clean, but preference and collaborative evidence disagree."
    elif cf_label == "limited":
        conflict_source = "CF evidence is limited."
    else:
        conflict_source = f"CF evidence is {cf_label}."
    if decision == "increase_base_score":
        why = "because preference and CF evidence agree."
    elif decision == "decrease_base_score":
        why = "because negative preference or CF evidence is strong."
    else:
        why = "because evidence is mixed or conflict limits confidence."
    return _ces_clip_reason(
        f"{title} has {preference_label} preference evidence. {conflict_source} "
        f"Feature construction {decision_text} {why}"
    )


def _ces_continuous_tendency(
    short_score: int,
    long_score: int,
    collab_score: int,
    overall_conflict_level: int,
    support_strength: float,
    conflict_strength: float,
) -> float:
    normalized_short = (short_score - 3) / 2
    normalized_long = (long_score - 3) / 2
    normalized_collab = (collab_score - 3) / 2
    normalized_conflict = (overall_conflict_level - 1) / 4
    net_path_strength = (support_strength - conflict_strength) / max(
        support_strength + conflict_strength,
        1e-6,
    )
    evidence_score = (
        0.30 * normalized_short
        + 0.25 * normalized_long
        + 0.30 * normalized_collab
        - 0.25 * normalized_conflict
        + 0.20 * net_path_strength
    )
    return _clip_float(0.5 + 0.25 * evidence_score, 0.1, 0.9, 0.5)


def _ces_decision(
    *,
    short_score: int,
    long_score: int,
    collab_score: int,
    overall_conflict_level: int,
    path_conflict_ratio: float,
    evidence_disagreement_level: int,
    support_strength: float,
    conflict_strength: float,
    key_confidences: list[float],
    fallback_used: bool,
) -> str:
    # 1. If evidence generation failed, keep the base score.
    if fallback_used or any(confidence <= 0.0 for confidence in key_confidences):
        return "keep_base_score"

    # 2. Strong negative cases should be checked BEFORE generic keep rules.
    # This prevents all negative cases from being swallowed by evidence_disagreement_level >= 3.
    if (
        (short_score <= 2 and collab_score <= 2)
        or (long_score <= 2 and collab_score <= 2)
        or (
            conflict_strength > 1.8 * max(support_strength, 1e-6)
            and short_score <= 3
            and long_score <= 3
        )
        or (
            overall_conflict_level >= 5
            and collab_score <= 2
            and (short_score <= 3 or long_score <= 3)
        )
    ):
        return "decrease_base_score"

    # 3. Protective keep cases.
    # Positive preference but weak/conflicting CF should not be directly decreased.
    if short_score >= 4 and long_score >= 4 and collab_score <= 3 and overall_conflict_level >= 4:
        return "keep_base_score"

    # Short-term mismatch but long-term and CF support: mixed evidence, not direct decrease.
    if short_score <= 2 and long_score >= 4 and collab_score >= 4:
        return "keep_base_score"

    # Long-term mismatch but short-term and CF support: mixed evidence, not direct decrease.
    if long_score <= 2 and short_score >= 4 and collab_score >= 4:
        return "keep_base_score"

    # Moderate path conflict: keep unless support clearly dominates.
    if overall_conflict_level == 3 and path_conflict_ratio > 0.20:
        return "keep_base_score"

    # Strong evidence disagreement among short/long/collab: keep.
    if evidence_disagreement_level >= 3:
        return "keep_base_score"

    # 4. Strong positive agreement.
    if (
        short_score >= 4
        and long_score >= 4
        and collab_score >= 4
        and overall_conflict_level <= 2
    ):
        return "increase_base_score"

    # 5. Mild positive case with moderate conflict only if support clearly dominates.
    if (
        overall_conflict_level == 3
        and path_conflict_ratio <= 0.20
        and evidence_disagreement_level <= 2
        and support_strength > 1.5 * max(conflict_strength, 1e-6)
        and short_score >= 4
        and long_score >= 4
        and collab_score >= 4
    ):
        return "increase_base_score"

    return "keep_base_score"


def _ces_confidence(
    *,
    decision: str,
    overall_conflict_level: int,
    evidence_disagreement_level: int,
    key_confidences: list[float],
    fallback_used: bool,
) -> float:
    if fallback_used:
        return 0.0
    avg_confidence = sum(key_confidences) / max(len(key_confidences), 1)
    any_zero = any(confidence <= 0.0 for confidence in key_confidences)
    if evidence_disagreement_level <= 2 and overall_conflict_level <= 2 and decision == "increase_base_score":
        confidence = 0.80 + 0.15 * avg_confidence
    elif overall_conflict_level == 3 or evidence_disagreement_level >= 3:
        confidence = 0.45 + 0.25 * avg_confidence
    elif overall_conflict_level >= 4:
        confidence = 0.40 + 0.20 * avg_confidence
    else:
        confidence = 0.55 + 0.20 * avg_confidence
    if any_zero:
        confidence = min(confidence, 0.60)
    if overall_conflict_level >= 4:
        confidence = min(confidence, 0.65)
    return _clip_float(confidence, 0.0, 0.95, 0.0)


def _ces_debug(
    *,
    raw_evidence: dict[str, Any],
    final_evidence: dict[str, Any],
    sample_context: dict[str, Any] | None,
    path_conflict_level: int,
    evidence_disagreement_level: int,
    support_strength: float,
    conflict_strength: float,
    fallback_used: bool,
) -> dict[str, Any]:
    return {
        "fallback_used": fallback_used,
        "fallback_stage": "feature_construction" if fallback_used else None,
        "full_verbose_reason": raw_evidence.get("reason", ""),
        "top_support_paths": _ces_top_paths(sample_context, "support"),
        "top_conflict_paths": _ces_top_paths(sample_context, "conflict"),
        "support_strength": support_strength,
        "conflict_strength": conflict_strength,
        "path_conflict_level": path_conflict_level,
        "evidence_disagreement_level": evidence_disagreement_level,
        "overall_conflict_level": final_evidence["conflict_level"],
        "raw_feature_evidence": raw_evidence,
        "raw_feature_decision": raw_evidence.get("decision"),
        "raw_feature_tendency": raw_evidence.get("agent_click_tendency"),
        "rule_verified_decision": final_evidence.get("decision"),
        "rule_verified_tendency": final_evidence.get("agent_click_tendency"),
        "final_reason": final_evidence["reason"],
    }


def normalize_ces_evidence(
    evidence: dict[str, Any],
    *,
    sample_context: dict[str, Any] | None = None,
    short_term: dict[str, Any] | None = None,
    long_term: dict[str, Any] | None = None,
    collaborative: dict[str, Any] | None = None,
) -> dict[str, Any]:
    short_score = _as_int((short_term or evidence).get("short_term_match"), _as_int(evidence.get("short_term_match"), 3))
    long_score = _as_int((long_term or evidence).get("long_term_match"), _as_int(evidence.get("long_term_match"), 3))
    collab_score = _as_int((collaborative or evidence).get("collaborative_support"), _as_int(evidence.get("collaborative_support"), 3))
    support_strength, conflict_strength = _ces_path_strengths(sample_context)
    path_conflict_level = _ces_path_conflict_level(sample_context)
    evidence_disagreement_level = _ces_evidence_disagreement_level(short_score, long_score, collab_score)
    overall_conflict_level = max(path_conflict_level, evidence_disagreement_level)
    fallback_used = _ces_has_fallback(evidence, short_term, long_term, collaborative)
    key_confidences = [
        _as_float((short_term or {}).get("confidence"), 0.0),
        _as_float((long_term or {}).get("confidence"), 0.0),
        _as_float((collaborative or {}).get("confidence"), 0.0),
    ]

    if fallback_used:
        final_evidence = fallback_ces_evidence()
    else:
        tendency = _ces_continuous_tendency(
            short_score,
            long_score,
            collab_score,
            overall_conflict_level,
            support_strength,
            conflict_strength,
        )
        if (
            short_score >= 4
            and long_score >= 4
            and (overall_conflict_level >= 4 or _path_conflict_ratio(sample_context) > 0.20 or collab_score <= 3)
        ):
            tendency = _clip_float(tendency, 0.40, 0.50, 0.45)
        if short_score <= 2 and long_score >= 4 and collab_score >= 4:
            tendency = _clip_float(tendency, 0.45, 0.55, 0.50)
        decision = _ces_decision(
            short_score=short_score,
            long_score=long_score,
            collab_score=collab_score,
            overall_conflict_level=overall_conflict_level,
            path_conflict_ratio=_path_conflict_ratio(sample_context),
            evidence_disagreement_level=evidence_disagreement_level,
            support_strength=support_strength,
            conflict_strength=conflict_strength,
            key_confidences=key_confidences,
            fallback_used=False,
        )
        confidence = _ces_confidence(
            decision=decision,
            overall_conflict_level=overall_conflict_level,
            evidence_disagreement_level=evidence_disagreement_level,
            key_confidences=key_confidences,
            fallback_used=False,
        )

        # Let the raw feature proposal have a small influence only if it agrees with the rule-verified decision.
        raw_tendency = _as_float(evidence.get("agent_click_tendency"), 0.5)
        raw_decision = _choice(evidence.get("decision"), VALID_DECISIONS, "keep_base_score")

        if raw_decision == decision:
            tendency = _clip_float(
                0.75 * tendency + 0.25 * raw_tendency,
                0.1,
                0.9,
                tendency,
            )
            confidence = _clip_float(
                confidence + 0.03,
                0.0,
                0.95,
                confidence,
            )

        preference_label = _ces_preference_label(short_score, long_score)
        cf_label = _ces_cf_label(collab_score, sample_context, path_conflict_level)
        final_evidence = {
            "agent_click_tendency": tendency,
            "short_term_match": short_score,
            "long_term_match": long_score,
            "collaborative_support": collab_score,
            "conflict_level": overall_conflict_level,
            "confidence": confidence,
            "decision": decision,
            "reason": _ces_reason(
                title=_ces_candidate_title(sample_context),
                preference_label=preference_label,
                cf_label=cf_label,
                decision=decision,
                path_conflict_ratio=_path_conflict_ratio(sample_context),
                evidence_disagreement_level=evidence_disagreement_level,
            ),
        }

    final_evidence["_debug"] = _ces_debug(
        raw_evidence=evidence,
        final_evidence=final_evidence,
        sample_context=sample_context,
        path_conflict_level=path_conflict_level,
        evidence_disagreement_level=evidence_disagreement_level,
        support_strength=support_strength,
        conflict_strength=conflict_strength,
        fallback_used=fallback_used,
    )
    return final_evidence


def parse_ces_output_strict(
    text: str,
    *,
    sample_context: dict[str, Any] | None = None,
    short_term: dict[str, Any] | None = None,
    long_term: dict[str, Any] | None = None,
    collaborative: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data = extract_json_from_text(text)
    fallback = fallback_ces_evidence()
    parsed = {
        "agent_click_tendency": _clip_float(data.get("agent_click_tendency"), 0.0, 1.0, fallback["agent_click_tendency"]),
        "short_term_match": _clip_int(data.get("short_term_match"), 1, 5, fallback["short_term_match"]),
        "long_term_match": _clip_int(data.get("long_term_match"), 1, 5, fallback["long_term_match"]),
        "collaborative_support": _clip_int(data.get("collaborative_support"), 1, 5, fallback["collaborative_support"]),
        "conflict_level": _clip_int(data.get("conflict_level"), 1, 5, fallback["conflict_level"]),
        "confidence": _clip_float(data.get("confidence"), 0.0, 1.0, fallback["confidence"]),
        "decision": _choice(data.get("decision"), VALID_DECISIONS, fallback["decision"]),
        "reason": str(data.get("reason", fallback["reason"])),
    }
    if sample_context is None and short_term is None and long_term is None and collaborative is None:
        return parsed
    return normalize_ces_evidence(
        parsed,
        sample_context=sample_context,
        short_term=short_term,
        long_term=long_term,
        collaborative=collaborative,
    )


def parse_ces_output(
    text: str,
    *,
    sample_context: dict[str, Any] | None = None,
    short_term: dict[str, Any] | None = None,
    long_term: dict[str, Any] | None = None,
    collaborative: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        return parse_ces_output_strict(
            text,
            sample_context=sample_context,
            short_term=short_term,
            long_term=long_term,
            collaborative=collaborative,
        )
    except Exception:
        return fallback_ces_evidence()
