"""Path scoring helpers for CF evidence."""

from __future__ import annotations

from typing import Any


def interaction_strength(label: int | float | None) -> float:
    if label == 1:
        return 1.0
    if label == 0:
        return -1.0
    return 0.0


def support_type_from_score(score: float) -> str:
    if score > 0:
        return "support"
    if score < 0:
        return "conflict"
    return "weak"


def _sim(similarity: dict[Any, dict[Any, float]], left: Any, right: Any) -> float:
    return float(similarity.get(left, {}).get(right, similarity.get(right, {}).get(left, 0.0)))


def score_item_path(
    history_item_id: Any,
    candidate_item_id: Any,
    item_similarity: dict[Any, dict[Any, float]],
    history_label: int | float | None,
) -> float:
    """Score signed item-item evidence from a historical feedback edge."""
    return _sim(item_similarity, history_item_id, candidate_item_id) * interaction_strength(history_label)


def score_user_path(
    user_id: Any,
    similar_user_id: Any,
    candidate_item_id: Any,
    user_similarity: dict[Any, dict[Any, float]],
    user_item_label: dict[tuple[Any, Any], int],
) -> float:
    return _sim(user_similarity, user_id, similar_user_id) * interaction_strength(
        user_item_label.get((similar_user_id, candidate_item_id))
    )


def score_multi_hop_path(
    user_id: Any,
    history_item_id: Any,
    similar_user_id: Any,
    candidate_item_id: Any,
    user_similarity: dict[Any, dict[Any, float]],
    item_similarity: dict[Any, dict[Any, float]],
    user_item_label: dict[tuple[Any, Any], int],
) -> float:
    """U → similar user → observed bridge item → similar candidate: Eq. 6."""
    return (
        _sim(user_similarity, user_id, similar_user_id)
        * interaction_strength(user_item_label.get((similar_user_id, history_item_id)))
        * _sim(item_similarity, history_item_id, candidate_item_id)
    )
