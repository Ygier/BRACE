"""Rule-based hard-sample router."""

from __future__ import annotations

from typing import Any

import pandas as pd
import numpy as np

from agentic_cf_ctr.routing.sample_types import SampleType


ROUTED_SAMPLE_COLUMNS = [
    "sample_id",
    "sample_type",
    "agent_used",
    "route_score",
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


def _route_score(row: pd.Series | dict[str, Any], config: dict[str, Any]) -> float:
    return float(
        float(config.get("alpha", 1.0)) * float(row["base_uncertainty"])
        + float(config.get("beta", 1.0)) * float(row["path_conflict"])
        + float(config.get("gamma", 1.0)) * float(row["max_path_strength"])
        + float(config.get("delta", 0.0)) * float(row["item_tailness"])
        + float(config.get("eta", 0.0)) * float(row["user_sparsity"])
    )


def _old_conflict_candidate(sample: dict[str, Any], config: dict[str, Any]) -> bool:
    uncertainty_threshold = float(config.get("uncertainty_threshold", 0.7))
    conflict_threshold = float(config.get("conflict_threshold", 0.5))
    strength_threshold = float(config.get("strength_threshold", 0.05))
    return (
        float(sample["base_uncertainty"]) < uncertainty_threshold
        and float(sample["path_conflict"]) >= conflict_threshold
        and float(sample["max_path_strength"]) >= strength_threshold
    )


def _strict_strength_conflict(sample: dict[str, Any], config: dict[str, Any]) -> bool:
    certain_uncertainty_threshold = float(config.get("certain_uncertainty_threshold", 0.60))
    min_conflict_path_count = int(config.get("min_conflict_path_count", 5))
    min_conflict_count = int(config.get("min_conflict_count", 2))
    strong_conflict_threshold = float(config.get("strong_conflict_threshold", 0.40))
    min_conflict_strength = float(config.get("min_conflict_strength", 0.25))
    min_max_conflict_strength = float(config.get("min_max_conflict_strength", 0.15))
    conflict_strength_ratio_threshold = float(config.get("conflict_strength_ratio_threshold", 0.35))
    min_conflict_to_support_ratio = float(config.get("min_conflict_to_support_ratio", 0.40))
    support_strength = float(sample.get("support_strength", 0.0))
    conflict_strength = float(sample.get("conflict_strength", 0.0))
    return (
        float(sample["base_uncertainty"]) <= certain_uncertainty_threshold
        and int(sample["path_count"]) >= min_conflict_path_count
        and int(sample["conflict_path_count"]) >= min_conflict_count
        and float(sample["path_conflict"]) >= strong_conflict_threshold
        and conflict_strength >= min_conflict_strength
        and float(sample.get("max_conflict_strength", 0.0)) >= min_max_conflict_strength
        and float(sample.get("conflict_strength_ratio", 0.0)) >= conflict_strength_ratio_threshold
        and conflict_strength >= min_conflict_to_support_ratio * max(support_strength, 1e-6)
    )


def _base_output(
    sample: dict[str, Any],
    config: dict[str, Any],
    sample_type: str,
    agent_used: int,
) -> dict[str, Any]:
    support_strength = float(sample.get("support_strength", 0.0))
    conflict_strength = float(sample.get("conflict_strength", 0.0))
    return {
        "sample_id": sample["sample_id"],
        "sample_type": sample_type,
        "agent_used": agent_used,
        "route_score": _route_score(sample, config),
        "base_uncertainty": float(sample["base_uncertainty"]),
        "path_count": int(sample["path_count"]),
        "support_path_count": int(sample["support_path_count"]),
        "conflict_path_count": int(sample["conflict_path_count"]),
        "max_path_strength": float(sample["max_path_strength"]),
        "avg_path_strength": float(sample["avg_path_strength"]),
        "path_conflict": float(sample["path_conflict"]),
        "support_strength": support_strength,
        "conflict_strength": conflict_strength,
        "max_support_strength": float(sample.get("max_support_strength", 0.0)),
        "max_conflict_strength": float(sample.get("max_conflict_strength", 0.0)),
        "conflict_strength_ratio": float(sample.get("conflict_strength_ratio", 0.0)),
        "net_path_strength": float(sample.get("net_path_strength", support_strength - conflict_strength)),
        "conflict_quality_score": float(sample.get("conflict_quality_score", 0.0)),
        "user_sparsity": float(sample["user_sparsity"]),
        "item_tailness": float(sample["item_tailness"]),
    }


def route_one(row: pd.Series | dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Route one sample without using its label.

    Dataframe-level quality filtering for old_rule_then_quality is implemented
    in route_dataframe(), where candidate ranking is available.
    """
    sample = row if isinstance(row, dict) else row.to_dict()
    mode = str(config.get("certain_conflict_mode", "strict_strength"))
    uncertainty_threshold = float(config.get("uncertainty_threshold", 0.7))
    min_path_count = int(config.get("min_path_count", 1))

    base_uncertainty = float(sample["base_uncertainty"])
    path_count = int(sample["path_count"])

    if base_uncertainty >= uncertainty_threshold and path_count >= min_path_count:
        sample_type = SampleType.UNCERTAIN_PATH_RICH.value
        agent_used = 1
    elif mode == "old_rule_then_quality" and _old_conflict_candidate(sample, config):
        sample_type = SampleType.CERTAIN_BUT_CONFLICT.value
        agent_used = 1
    elif mode == "strict_strength" and _strict_strength_conflict(sample, config):
        sample_type = SampleType.CERTAIN_BUT_CONFLICT.value
        agent_used = 1
    elif base_uncertainty >= uncertainty_threshold and path_count < min_path_count:
        sample_type = SampleType.UNCERTAIN_PATH_POOR.value
        agent_used = 0
    else:
        sample_type = SampleType.EASY_PATH_POOR.value
        agent_used = 0

    return _base_output(sample, config, sample_type, agent_used)


def _old_rule_then_quality_dataframe(
    route_features_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    df = route_features_df.copy()
    uncertainty_threshold = float(config.get("uncertainty_threshold", 0.7))
    min_path_count = int(config.get("min_path_count", 1))
    conflict_threshold = float(config.get("conflict_threshold", 0.5))
    strength_threshold = float(config.get("strength_threshold", 0.05))
    keep_ratio = float(config.get("certain_conflict_keep_ratio", 0.70))
    keep_ratio = min(max(keep_ratio, 0.0), 1.0)

    uncertain_rich = (
        (df["base_uncertainty"] >= uncertainty_threshold)
        & (df["path_count"] >= min_path_count)
    )
    old_candidates = (
        ~uncertain_rich
        & (df["base_uncertainty"] < uncertainty_threshold)
        & (df["path_conflict"] >= conflict_threshold)
        & (df["max_path_strength"] >= strength_threshold)
    )
    uncertain_poor = (
        ~uncertain_rich
        & ~old_candidates
        & (df["base_uncertainty"] >= uncertainty_threshold)
        & (df["path_count"] < min_path_count)
    )

    sample_type = pd.Series(SampleType.EASY_PATH_POOR.value, index=df.index, dtype=object)
    sample_type.loc[uncertain_poor] = SampleType.UNCERTAIN_PATH_POOR.value
    sample_type.loc[uncertain_rich] = SampleType.UNCERTAIN_PATH_RICH.value

    candidate_df = df.loc[old_candidates, ["conflict_quality_score"]].copy()
    if not candidate_df.empty and keep_ratio > 0.0:
        keep_count = min(int(np.ceil(len(candidate_df) * keep_ratio)), len(candidate_df))
        kept_index = (
            candidate_df.sort_values(
                ["conflict_quality_score"],
                ascending=False,
                kind="mergesort",
            )
            .head(keep_count)
            .index
        )
        sample_type.loc[kept_index] = SampleType.CERTAIN_BUT_CONFLICT.value

    records = []
    for index, row in df.iterrows():
        row_dict = row.to_dict()
        row_type = str(sample_type.loc[index])
        records.append(
            _base_output(
                row_dict,
                config,
                row_type,
                int(row_type in {SampleType.UNCERTAIN_PATH_RICH.value, SampleType.CERTAIN_BUT_CONFLICT.value}),
            )
        )
    return pd.DataFrame(records, columns=ROUTED_SAMPLE_COLUMNS)


def route_dataframe(route_features_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Route a dataframe of precomputed route features."""
    mode = str(config.get("certain_conflict_mode", "strict_strength"))
    if mode == "old_rule_then_quality":
        return _old_rule_then_quality_dataframe(route_features_df, config)
    if mode != "strict_strength":
        raise ValueError(
            f"Unsupported certain_conflict_mode: {mode}. "
            "Expected strict_strength or old_rule_then_quality."
        )
    routed_records = [route_one(row, config) for _, row in route_features_df.iterrows()]
    return pd.DataFrame(routed_records, columns=ROUTED_SAMPLE_COLUMNS)
