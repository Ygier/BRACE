"""Similarity helpers for train-only CF graph artifacts."""

from __future__ import annotations

import math
from typing import Any


def jaccard_similarity(set_a: set[Any], set_b: set[Any]) -> float:
    """Compute Jaccard similarity between two sets."""
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    if union == 0:
        return 0.0
    return float(intersection / union)


def _top_k_nested_similarity(entity_sets: dict[Any, set[Any]], top_k: int) -> dict[Any, dict[Any, float]]:
    entities = sorted(entity_sets)
    similarities: dict[Any, dict[Any, float]] = {entity: {} for entity in entities}
    for left_index, left_entity in enumerate(entities):
        left_set = entity_sets[left_entity]
        for right_entity in entities[left_index + 1 :]:
            score = jaccard_similarity(left_set, entity_sets[right_entity])
            if score <= 0:
                continue
            similarities[left_entity][right_entity] = score
            similarities[right_entity][left_entity] = score

    for entity, neighbor_scores in similarities.items():
        sorted_neighbors = sorted(neighbor_scores.items(), key=lambda item: (-item[1], str(item[0])))
        similarities[entity] = dict(sorted_neighbors[:top_k])
    return similarities


def compute_item_similarity(graph: dict[str, Any], top_k: int = 100) -> dict[Any, dict[Any, float]]:
    """Compute item-item Jaccard similarity from positive train users."""
    return _top_k_nested_similarity(graph.get("item_positive_users", {}), top_k=top_k)


def compute_user_similarity(graph: dict[str, Any], top_k: int = 100) -> dict[Any, dict[Any, float]]:
    """Compute user-user Jaccard similarity from positive train items."""
    return _top_k_nested_similarity(graph.get("user_positive_items", {}), top_k=top_k)


def compute_item_tailness(item_popularity: dict[Any, int]) -> dict[Any, float]:
    """Compute normalized item tailness from item popularity counts."""
    if not item_popularity:
        return {}

    raw_scores = {
        item_id: 1.0 / math.log1p(max(int(popularity), 1))
        for item_id, popularity in item_popularity.items()
    }
    min_score = min(raw_scores.values())
    max_score = max(raw_scores.values())
    if max_score == min_score:
        return {item_id: 0.0 for item_id in raw_scores}
    return {
        item_id: float((score - min_score) / (max_score - min_score))
        for item_id, score in raw_scores.items()
    }
