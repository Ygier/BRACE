"""CTR sample construction for MovieLens 100K."""

from __future__ import annotations

from typing import Any

import pandas as pd

from agentic_cf_ctr.datasets.ml100k.feature_builder import attach_user_item_features


CTR_SAMPLE_COLUMNS = [
    "sample_id",
    "user_id",
    "candidate_item_id",
    "label",
    "timestamp",
    "user_history_item_ids",
    "user_history_labels",
    "user_history_timestamps",
    "gender",
    "age",
    "occupation",
    "candidate_title",
    "candidate_genres",
    "candidate_year",
]


def _history_before(user_rows: list[dict[str, Any]], timestamp: Any) -> list[dict[str, Any]]:
    return [row for row in user_rows if row["timestamp"] < timestamp]


def build_samples(
    interactions_df: pd.DataFrame,
    users_df: pd.DataFrame,
    items_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build one CTR sample per interaction with strictly past user history."""
    required_columns = {"user_id", "item_id", "label", "timestamp"}
    missing_columns = required_columns - set(interactions_df.columns)
    if missing_columns:
        raise ValueError(f"interactions_df is missing required columns: {sorted(missing_columns)}")

    sorted_df = interactions_df.sort_values(
        ["timestamp", "user_id", "item_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    user_histories: dict[Any, list[dict[str, Any]]] = {}
    for user_id, group in sorted_df.groupby("user_id", sort=False):
        user_histories[user_id] = group[["item_id", "label", "timestamp"]].to_dict("records")

    sample_rows: list[dict[str, Any]] = []
    for row_index, row in sorted_df.iterrows():
        timestamp = row["timestamp"]
        user_id = row["user_id"]
        candidate_item_id = row["item_id"]
        history = _history_before(user_histories[user_id], timestamp)
        sample_rows.append(
            {
                "sample_id": f"{user_id}_{candidate_item_id}_{timestamp}_{row_index}",
                "user_id": user_id,
                "candidate_item_id": candidate_item_id,
                "label": int(row["label"]),
                "timestamp": timestamp,
                "user_history_item_ids": [item["item_id"] for item in history],
                "user_history_labels": [int(item["label"]) for item in history],
                "user_history_timestamps": [item["timestamp"] for item in history],
            }
        )

    samples_df = pd.DataFrame(sample_rows)
    samples_df = attach_user_item_features(samples_df, users_df, items_df)
    return samples_df[CTR_SAMPLE_COLUMNS].copy()
