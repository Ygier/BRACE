"""Feature aggregation for extracted CF paths."""

from __future__ import annotations

from typing import Any


def build_path_features(paths: list[dict[str, Any]]) -> dict[str, float | int]:
    """Build router-ready aggregate features from path evidence."""
    if not paths:
        return {
            "path_count": 0,
            "support_path_count": 0,
            "conflict_path_count": 0,
            "max_path_strength": 0.0,
            "avg_path_strength": 0.0,
            "path_conflict": 0.0,
            "support_strength": 0.0,
            "conflict_strength": 0.0,
            "max_support_strength": 0.0,
            "max_conflict_strength": 0.0,
            "conflict_strength_ratio": 0.0,
            "net_path_strength": 0.0,
        }

    path_count = len(paths)
    support_path_count = sum(1 for path in paths if path.get("support_type") == "support")
    conflict_path_count = sum(1 for path in paths if path.get("support_type") == "conflict")
    strengths = [abs(float(path.get("path_score", 0.0))) for path in paths]
    support_strengths = [
        abs(float(path.get("path_score", 0.0)))
        for path in paths
        if path.get("support_type") == "support"
    ]
    conflict_strengths = [
        abs(float(path.get("path_score", 0.0)))
        for path in paths
        if path.get("support_type") == "conflict"
    ]
    support_strength = float(sum(support_strengths))
    conflict_strength = float(sum(conflict_strengths))
    return {
        "path_count": path_count,
        "support_path_count": support_path_count,
        "conflict_path_count": conflict_path_count,
        "max_path_strength": float(max(strengths)),
        "avg_path_strength": float(sum(strengths) / path_count),
        "path_conflict": float(conflict_path_count / max(path_count, 1)),
        "support_strength": support_strength,
        "conflict_strength": conflict_strength,
        "max_support_strength": float(max(support_strengths, default=0.0)),
        "max_conflict_strength": float(max(conflict_strengths, default=0.0)),
        "conflict_strength_ratio": float(
            conflict_strength / (support_strength + conflict_strength + 1e-6)
        ),
        "net_path_strength": float(support_strength - conflict_strength),
    }
