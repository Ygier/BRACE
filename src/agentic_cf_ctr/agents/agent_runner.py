"""Build label-free agent context from histories, metadata and train-only paths."""
from __future__ import annotations
import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from agentic_cf_ctr.agents.prompt_builder import sanitize_context
from agentic_cf_ctr.common.io_utils import read_parquet


def _to_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, float) and np.isnan(value):
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = ast.literal_eval(stripped)
            except (SyntaxError, ValueError):
                parsed = []
            return list(parsed) if isinstance(parsed, (list, tuple)) else []
        return [item for item in stripped.split("|") if item]
    return [value]


def _paths_by_type(path_record: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    paths = path_record.get("paths", [])
    return {
        "item_path": [path for path in paths if path.get("path_type") == "item_path"],
        "user_path": [path for path in paths if path.get("path_type") == "user_path"],
        "multi_hop_path": [path for path in paths if path.get("path_type") == "multi_hop_path"],
    }


def _genre_distribution(candidate_genres: Any) -> dict[str, int]:
    return dict(Counter(_split_genres(candidate_genres)))


def _split_genres(value: Any) -> list[str]:
    genres: list[str] = []
    for genre in _to_list(value):
        genres.extend(str(part) for part in str(genre).split("|") if part)
    return genres


def _build_item_feature_lookup(items_path: str | None) -> dict[str, dict[str, Any]]:
    if not items_path:
        return {}
    path = Path(items_path)
    if not path.exists():
        return {}
    items_df = read_parquet(path)
    if "item_id" not in items_df.columns:
        return {}
    return {
        str(row["item_id"]): row.to_dict()
        for _, row in items_df.iterrows()
    }


def _history_genre_preference(
    history_item_ids: list[Any],
    history_labels: list[Any],
    item_feature_lookup: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    item_feature_lookup = item_feature_lookup or {}
    liked: Counter[str] = Counter()
    disliked: Counter[str] = Counter()
    all_seen: Counter[str] = Counter()
    missing_item_count = 0

    for item_id, feedback in zip(history_item_ids, history_labels):
        item_features = item_feature_lookup.get(str(item_id), {})
        genres = _split_genres(item_features.get("candidate_genres", []))
        if not genres:
            missing_item_count += 1
            continue
        all_seen.update(genres)
        try:
            numeric_feedback = int(feedback)
        except (TypeError, ValueError):
            numeric_feedback = -1
        if numeric_feedback == 1:
            liked.update(genres)
        elif numeric_feedback == 0:
            disliked.update(genres)

    return {
        "history_item_count": len(history_item_ids),
        "items_with_missing_genres": missing_item_count,
        "all_genres": dict(all_seen),
        "liked_genres": dict(liked),
        "disliked_genres": dict(disliked),
    }


def _build_sample_context(
    sample_row: pd.Series,
    routed_row: pd.Series,
    path_record: dict[str, Any],
    base_row: pd.Series,
    item_feature_lookup: dict[str, dict[str, Any]] | None = None,
    preference_signal_limit: int | None = None,
) -> dict[str, Any]:
    sample = sample_row.to_dict()
    routed = routed_row.to_dict()
    base = base_row.to_dict()
    split_paths = _paths_by_type(path_record)
    history_item_ids = _to_list(sample.get("user_history_item_ids", []))
    history_labels = _to_list(sample.get("user_history_labels", []))
    history_timestamps = _to_list(sample.get("user_history_timestamps", []))
    prompt_history_item_ids = history_item_ids
    prompt_history_labels = history_labels
    if preference_signal_limit is not None and preference_signal_limit > 0:
        prompt_history_item_ids = history_item_ids[-preference_signal_limit:]
        prompt_history_labels = history_labels[-preference_signal_limit:]

    candidate_item = {
        "candidate_item_id": sample.get("candidate_item_id"),
        "candidate_title": sample.get("candidate_title"),
        "candidate_genres": sample.get("candidate_genres"),
        "candidate_year": sample.get("candidate_year"),
    }
    context = {
        "sample_id": sample.get("sample_id"),
        "user_id": sample.get("user_id"),
        "candidate_item": candidate_item,
        "user_history_item_ids": prompt_history_item_ids,
        "user_history_labels": prompt_history_labels,
        "user_history_timestamps": history_timestamps,
        "recent_history": {
            "user_history_item_ids": history_item_ids[-10:],
            "user_history_labels": history_labels[-10:],
            "user_history_timestamps": history_timestamps[-10:],
        },
        "long_term_summary": {
            "history_length": len(history_item_ids),
            "gender": sample.get("gender"),
            "age": sample.get("age"),
            "occupation": sample.get("occupation"),
        },
        "historical_genre_preference": _history_genre_preference(
            history_item_ids,
            history_labels,
            item_feature_lookup,
        ),
        "candidate_genre_distribution": _genre_distribution(sample.get("candidate_genres", [])),
        "item_paths": split_paths["item_path"],
        "user_paths": split_paths["user_path"],
        "multi_hop_paths": split_paths["multi_hop_path"],
        "path_features": path_record.get("path_features", {}),
        "base_score": base.get("base_score"),
        "base_uncertainty": routed.get("base_uncertainty"),
    }
    return sanitize_context(context)

