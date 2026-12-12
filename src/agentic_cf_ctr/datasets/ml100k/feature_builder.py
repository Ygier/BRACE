"""Feature vocabulary and feature attachment helpers."""

from __future__ import annotations

from typing import Any

import pandas as pd


def _genre_values(items_df: pd.DataFrame) -> list[str]:
    genres: set[str] = set()
    for value in items_df.get("candidate_genres", pd.Series(dtype=str)).dropna():
        if isinstance(value, list):
            genres.update(str(genre) for genre in value)
        else:
            genres.update(genre for genre in str(value).split("|") if genre)
    return sorted(genres)


def build_feature_vocab(
    users_df: pd.DataFrame,
    items_df: pd.DataFrame,
    interactions_df: pd.DataFrame,
) -> dict[str, Any]:
    """Build lightweight feature vocab metadata from processed ML100K tables."""
    return {
        "num_users": int(users_df["user_id"].nunique()),
        "num_items": int(items_df["item_id"].nunique()),
        "num_interaction_users": int(interactions_df["user_id"].nunique()),
        "num_interaction_items": int(interactions_df["item_id"].nunique()),
        "gender_vocab": sorted(users_df["gender"].dropna().astype(str).unique().tolist()),
        "age_vocab": sorted(int(age) for age in users_df["age"].dropna().unique().tolist()),
        "occupation_vocab": sorted(users_df["occupation"].dropna().astype(str).unique().tolist()),
        "genre_vocab": _genre_values(items_df),
    }


def attach_user_item_features(
    samples_df: pd.DataFrame,
    users_df: pd.DataFrame,
    items_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach user and candidate item features to CTR samples."""
    enriched_df = samples_df.merge(users_df, on="user_id", how="left", validate="many_to_one")
    enriched_df = enriched_df.merge(
        items_df,
        left_on="candidate_item_id",
        right_on="item_id",
        how="left",
        validate="many_to_one",
    )
    if "item_id" in enriched_df.columns:
        enriched_df = enriched_df.drop(columns=["item_id"])
    if "zip_code" in enriched_df.columns:
        enriched_df = enriched_df.drop(columns=["zip_code"])
    return enriched_df
