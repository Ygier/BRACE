"""Feature construction for rule-based hard-sample routing."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agentic_cf_ctr.common.io_utils import read_jsonl
from agentic_cf_ctr.cf_graph.path_features import build_path_features
from agentic_cf_ctr.routing.uncertainty import entropy_uncertainty


PATH_FEATURE_COLUMNS = [
    "path_count",
    "support_path_count",
    "conflict_path_count",
    "max_path_strength",
    "avg_path_strength",
    "path_conflict",
    "support_strength",
    "conflict_strength",
    "max_support_strength",
    "max_conflict_strength",
    "conflict_strength_ratio",
    "net_path_strength",
]

ROUTE_FEATURE_COLUMNS = [
    "sample_id",
    "base_uncertainty",
    "path_count",
    "support_path_count",
    "conflict_path_count",
    "max_path_strength",
    "avg_path_strength",
    "path_conflict",
    "support_strength",
    "conflict_strength",
    "max_support_strength",
    "max_conflict_strength",
    "conflict_strength_ratio",
    "net_path_strength",
    "conflict_quality_score",
    "user_sparsity",
    "item_tailness",
]


DEFAULT_PATH_FEATURES = {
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


def _add_conflict_quality_score(df: pd.DataFrame) -> pd.DataFrame:
    support_strength = pd.to_numeric(df.get("support_strength", 0.0), errors="coerce").fillna(0.0)
    conflict_strength = pd.to_numeric(df.get("conflict_strength", 0.0), errors="coerce").fillna(0.0)
    path_conflict = pd.to_numeric(df.get("path_conflict", 0.0), errors="coerce").fillna(0.0)
    conflict_strength_ratio = pd.to_numeric(
        df.get("conflict_strength_ratio", 0.0),
        errors="coerce",
    ).fillna(0.0)
    max_conflict_strength = pd.to_numeric(
        df.get("max_conflict_strength", 0.0),
        errors="coerce",
    ).fillna(0.0)
    conflict_to_support_ratio = conflict_strength / support_strength.clip(lower=1e-6)
    max_conflict_strength_norm = (max_conflict_strength / 0.3).clip(upper=1.0)
    df["conflict_quality_score"] = (
        0.35 * path_conflict
        + 0.35 * conflict_strength_ratio
        + 0.20 * conflict_to_support_ratio.clip(upper=1.0)
        + 0.10 * max_conflict_strength_norm
    ).astype(float)
    return df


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


def _user_sparsity(history_items: Any) -> float:
    history_len = len(_to_list(history_items))
    return float(1.0 / math.log(2.0 + history_len))


def _normalize_tailness_from_popularity(item_popularity_df: pd.DataFrame) -> pd.DataFrame:
    df = item_popularity_df.copy()
    if "item_tailness" in df.columns:
        return df[["item_id", "item_tailness"]].copy()
    if "popularity" not in df.columns:
        raise ValueError("item_popularity_df must contain either item_tailness or popularity.")

    raw_tailness = 1.0 / np.log1p(df["popularity"].clip(lower=1).astype(float))
    min_score = float(raw_tailness.min())
    max_score = float(raw_tailness.max())
    if max_score == min_score:
        df["item_tailness"] = 0.0
    else:
        df["item_tailness"] = (raw_tailness - min_score) / (max_score - min_score)
    return df[["item_id", "item_tailness"]].copy()


def load_path_features(path_jsonl: str | Path) -> pd.DataFrame:
    """Load path_features from CF path JSONL into a dataframe."""
    records = []
    for record in read_jsonl(path_jsonl):
        computed_features = build_path_features(record.get("paths", []))
        features = {
            **DEFAULT_PATH_FEATURES,
            **computed_features,
            **record.get("path_features", {}),
        }
        features["sample_id"] = record["sample_id"]
        records.append(features)
    return pd.DataFrame(records, columns=["sample_id"] + PATH_FEATURE_COLUMNS)


def build_route_features(
    base_pred_df: pd.DataFrame,
    sample_df: pd.DataFrame,
    path_feature_df: pd.DataFrame,
    item_popularity_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build router input features using joins on sample_id and candidate item id."""
    required_base_columns = {"sample_id", "candidate_item_id", "base_score"}
    required_sample_columns = {"sample_id", "user_history_item_ids"}
    missing_base = required_base_columns - set(base_pred_df.columns)
    missing_sample = required_sample_columns - set(sample_df.columns)
    if missing_base:
        raise ValueError(f"base_pred_df is missing required columns: {sorted(missing_base)}")
    if missing_sample:
        raise ValueError(f"sample_df is missing required columns: {sorted(missing_sample)}")

    route_df = base_pred_df[["sample_id", "candidate_item_id", "base_score"]].copy()
    route_df["base_uncertainty"] = route_df["base_score"].map(entropy_uncertainty)

    sample_features = sample_df[["sample_id", "user_history_item_ids"]].copy()
    sample_features["user_sparsity"] = sample_features["user_history_item_ids"].map(_user_sparsity)
    route_df = route_df.merge(sample_features[["sample_id", "user_sparsity"]], on="sample_id", how="left")

    if path_feature_df.empty:
        path_feature_df = pd.DataFrame(columns=["sample_id"] + PATH_FEATURE_COLUMNS)
    route_df = route_df.merge(path_feature_df[["sample_id"] + PATH_FEATURE_COLUMNS], on="sample_id", how="left")
    for column, default_value in DEFAULT_PATH_FEATURES.items():
        route_df[column] = route_df[column].fillna(default_value)

    tailness_df = _normalize_tailness_from_popularity(item_popularity_df)
    route_df = route_df.merge(
        tailness_df,
        left_on="candidate_item_id",
        right_on="item_id",
        how="left",
    )
    route_df["item_tailness"] = route_df["item_tailness"].fillna(1.0)

    route_df["user_sparsity"] = route_df["user_sparsity"].fillna(1.0)
    for column in PATH_FEATURE_COLUMNS:
        if column.endswith("_count") or column == "path_count":
            route_df[column] = route_df[column].astype(int)
        else:
            route_df[column] = route_df[column].astype(float)
    route_df = _add_conflict_quality_score(route_df)

    return route_df[ROUTE_FEATURE_COLUMNS].copy()
