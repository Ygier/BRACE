"""Rating-to-CTR preprocessing utilities shared by explicit-feedback datasets."""

from __future__ import annotations

import pandas as pd


INTERACTION_COLUMNS = ["user_id", "item_id", "rating", "label", "timestamp"]


def preprocess_interactions(ratings_df: pd.DataFrame) -> pd.DataFrame:
    """Map ratings 1/2 to negative and 4/5 to positive after dropping rating 3."""
    required_columns = {"user_id", "item_id", "rating", "timestamp"}
    missing_columns = required_columns - set(ratings_df.columns)
    if missing_columns:
        raise ValueError(f"ratings_df is missing required columns: {sorted(missing_columns)}")

    interactions_df = ratings_df.loc[ratings_df["rating"] != 3].copy()
    interactions_df["label"] = interactions_df["rating"].map({1: 0, 2: 0, 4: 1, 5: 1})
    if interactions_df["label"].isna().any():
        invalid_ratings = sorted(interactions_df.loc[interactions_df["label"].isna(), "rating"].unique())
        raise ValueError(f"Unexpected rating values after filtering rating == 3: {invalid_ratings}")

    interactions_df["label"] = interactions_df["label"].astype(int)
    interactions_df = interactions_df[INTERACTION_COLUMNS].copy()
    return interactions_df.sort_values(["timestamp", "user_id", "item_id"]).reset_index(drop=True)
