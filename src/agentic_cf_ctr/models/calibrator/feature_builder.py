"""Build fusion features for CTR calibrators."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from agentic_cf_ctr.common.io_utils import read_jsonl, read_parquet


HIDDEN_COLUMNS = [f"base_hidden_{i}" for i in range(32)]
BASE_FEATURE_COLUMNS = ["base_score", "base_logit"] + HIDDEN_COLUMNS

PATH_FEATURE_COLUMNS = [
    "base_uncertainty",
    "path_count",
    "support_path_count",
    "conflict_path_count",
    "max_path_strength",
    "avg_path_strength",
    "path_conflict",
    "user_sparsity",
    "item_tailness",
    "agent_used",
]

AGENT_RAW_FEATURE_COLUMNS = [
    "agent_click_tendency",
    "short_term_match",
    "long_term_match",
    "collaborative_support",
    "conflict_level",
    "confidence",
]

DECISION_FEATURE_COLUMNS = [
    "decision_increase",
    "decision_keep",
    "decision_decrease",
]

DERIVED_FEATURE_COLUMNS = [
    "agent_valid",
    "agent_tendency_centered",
    "short_term_norm",
    "long_term_norm",
    "collaborative_norm",
    "conflict_norm",
    "confidence_x_tendency",
    "base_x_agent",
    "path_conflict_x_confidence",
]

BASE_AGENT_FEATURE_COLUMNS = [
    "base_uncertainty",
    "agent_used",
    "agent_valid",
    "agent_click_tendency",
    "agent_tendency_centered",
    "short_term_norm",
    "long_term_norm",
    "collaborative_norm",
    "conflict_norm",
    "confidence",
    "decision_increase",
    "decision_keep",
    "decision_decrease",
    "confidence_x_tendency",
    "base_x_agent",
]

COMPONENT_BASE_FEATURE_COLUMNS = HIDDEN_COLUMNS + [
    "base_score",
    "base_logit",
    "base_uncertainty",
]

SHORT_COMPONENT_COLUMNS = [
    "short_term_match",
    "short_term_norm",
]

LONG_COMPONENT_COLUMNS = [
    "long_term_match",
    "long_term_norm",
]

COLLAB_COMPONENT_COLUMNS = [
    "collaborative_support",
    "collaborative_norm",
    "conflict_level",
    "conflict_norm",
    "path_conflict",
]

METADATA_COLUMNS = [
    "sample_id",
    "label",
    "base_score",
    "agent_used",
    "agent_valid",
    "sample_type",
    "decision",
    "reason",
]

NUMERIC_FILL_COLUMNS = sorted(
    set(
        BASE_FEATURE_COLUMNS
        + PATH_FEATURE_COLUMNS
        + AGENT_RAW_FEATURE_COLUMNS
        + DECISION_FEATURE_COLUMNS
        + DERIVED_FEATURE_COLUMNS
    )
)

VALID_DECISIONS = {"increase_base_score", "decrease_base_score", "keep_base_score"}
CONSERVATIVE_GATED_COLUMNS = [
    "agent_tendency_centered",
    "confidence_x_tendency",
    "base_x_agent",
    "path_conflict_x_confidence",
]


def _path_for_split(config: dict[str, Any], split: str, name: str) -> str:
    paths = config.get("paths", {})
    key = f"{split}_{name}"
    if key not in paths:
        raise KeyError(f"Missing calibrator path config: paths.{key}")
    return str(paths[key])


def read_agent_evidence(path: str | Path) -> pd.DataFrame:
    """Read agent evidence JSONL and return one row per sample_id."""
    records = read_jsonl(path)
    df = pd.DataFrame(records)
    required_defaults: dict[str, Any] = {
        "sample_id": "",
        "agent_used": 0,
        "agent_click_tendency": 0.5,
        "short_term_match": 0,
        "long_term_match": 0,
        "collaborative_support": 0,
        "conflict_level": 0,
        "confidence": 0.0,
        "decision": "keep_base_score",
        "reason": "",
    }
    for column, default in required_defaults.items():
        if column not in df.columns:
            df[column] = default
    df["sample_id"] = df["sample_id"].astype(str)
    return df[list(required_defaults)]


def _read_inputs(split: str, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = read_parquet(_path_for_split(config, split, "base_predictions"))
    routed = read_parquet(_path_for_split(config, split, "routed_samples"))
    agent = read_agent_evidence(_path_for_split(config, split, "agent_evidence"))
    return base, routed, agent


def _merge_inputs(base: pd.DataFrame, routed: pd.DataFrame, agent: pd.DataFrame) -> pd.DataFrame:
    for name, df in {"base": base, "routed": routed, "agent": agent}.items():
        if "sample_id" not in df.columns:
            raise ValueError(f"{name} input is missing sample_id.")
    merged = base.merge(routed, on="sample_id", how="left", suffixes=("", "_routed"))
    merged = merged.merge(agent, on="sample_id", how="left", suffixes=("", "_agent"))
    if "agent_used_agent" in merged.columns:
        # A routing prior does not indicate whether an evidence action ran.
        # Calibration and deployment must use the actual branch execution flag.
        merged["agent_used"] = merged["agent_used_agent"].fillna(0)
        merged = merged.drop(columns=["agent_used_agent"])
    return merged


def _normalize_decision(value: Any) -> str:
    decision = str(value) if value is not None else "keep_base_score"
    return decision if decision in VALID_DECISIONS else "keep_base_score"


def _add_decision_features(df: pd.DataFrame) -> pd.DataFrame:
    df["decision"] = df.get("decision", "keep_base_score")
    df["decision"] = df["decision"].fillna("keep_base_score").map(_normalize_decision)
    df["decision_increase"] = (df["decision"] == "increase_base_score").astype(float)
    df["decision_keep"] = (df["decision"] == "keep_base_score").astype(float)
    df["decision_decrease"] = (df["decision"] == "decrease_base_score").astype(float)
    return df


def _add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df["agent_valid"] = ((df["agent_used"] == 1) & (df["confidence"] > 0.0)).astype(float)
    df["agent_tendency_centered"] = df["agent_valid"] * (df["agent_click_tendency"] - 0.5)
    df["short_term_norm"] = df["agent_valid"] * df["short_term_match"] / 5.0
    df["long_term_norm"] = df["agent_valid"] * df["long_term_match"] / 5.0
    df["collaborative_norm"] = df["agent_valid"] * df["collaborative_support"] / 5.0
    df["conflict_norm"] = df["agent_valid"] * df["conflict_level"] / 5.0
    df["confidence_x_tendency"] = df["confidence"] * df["agent_tendency_centered"]
    df["base_x_agent"] = df["base_score"] * df["agent_tendency_centered"]
    df["path_conflict_x_confidence"] = df["path_conflict"] * df["confidence"]
    return df


def _apply_conservative_gating(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    dampen = float(
        config.get("conservative_gating", {}).get(
            "certain_but_conflict_dampen",
            0.3,
        )
    )
    mask = df["sample_type"].astype(str) == "CERTAIN_BUT_CONFLICT"
    for column in CONSERVATIVE_GATED_COLUMNS:
        df.loc[mask, column] = df.loc[mask, column] * dampen
    return df


def _prepare_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "reason" not in df.columns:
        df["reason"] = ""
    if "sample_type" not in df.columns:
        df["sample_type"] = ""
    for column in NUMERIC_FILL_COLUMNS:
        if column not in df.columns:
            df[column] = 0.0
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0.0)
    df["agent_used"] = df["agent_used"].astype(int)
    return df


def features_from_records(base: dict, preaction: dict, evidence: dict) -> pd.DataFrame:
    """The same label-free transform is used during calibration and deployment."""
    row = {**preaction, **base, **evidence}
    row.pop("label", None)
    frame = _add_decision_features(pd.DataFrame([row]))
    return _add_derived_features(_prepare_columns(frame))


def build_fusion_features(
    split: str,
    config: dict[str, Any],
    feature_set: str = "full",
) -> pd.DataFrame:
    """Build sample-level fusion features for a split using sample_id joins."""
    if split not in {"train", "calib_train", "val", "test"}:
        raise ValueError(f"Unsupported split: {split}. Expected train, calib_train, val, or test.")
    get_feature_columns(feature_set)
    base, routed, agent = _read_inputs(split, config)
    df = _merge_inputs(base, routed, agent)
    df = _add_decision_features(df)
    df = _prepare_columns(df)
    df = _add_derived_features(df)
    if feature_set == "full_conservative":
        df = _apply_conservative_gating(df, config)
    df = _prepare_columns(df)
    ordered_columns = list(dict.fromkeys(METADATA_COLUMNS + get_feature_columns("full")))
    return df[ordered_columns].copy()


def get_feature_columns(feature_set: str) -> list[str]:
    """Return model input columns for a supported feature set."""
    full_columns = list(
        dict.fromkeys(
            BASE_FEATURE_COLUMNS
            + PATH_FEATURE_COLUMNS
            + AGENT_RAW_FEATURE_COLUMNS
            + DECISION_FEATURE_COLUMNS
            + DERIVED_FEATURE_COLUMNS
        )
    )
    if feature_set == "base_only":
        return list(BASE_FEATURE_COLUMNS)
    if feature_set == "base_path":
        return list(dict.fromkeys(BASE_FEATURE_COLUMNS + PATH_FEATURE_COLUMNS))
    if feature_set == "base_agent":
        return list(dict.fromkeys(BASE_FEATURE_COLUMNS + BASE_AGENT_FEATURE_COLUMNS))
    if feature_set == "full":
        return full_columns
    if feature_set == "w_o_short":
        return [column for column in full_columns if column not in {"short_term_match", "short_term_norm"}]
    if feature_set == "w_o_long":
        return [column for column in full_columns if column not in {"long_term_match", "long_term_norm"}]
    if feature_set == "w_o_collab":
        return [
            column
            for column in full_columns
            if column
            not in {
                "collaborative_support",
                "collaborative_norm",
                "conflict_level",
                "conflict_norm",
                "path_conflict_x_confidence",
            }
        ]
    if feature_set == "full_conservative":
        return full_columns
    if feature_set == "base_short":
        return list(dict.fromkeys(COMPONENT_BASE_FEATURE_COLUMNS + SHORT_COMPONENT_COLUMNS))
    if feature_set == "base_long":
        return list(dict.fromkeys(COMPONENT_BASE_FEATURE_COLUMNS + LONG_COMPONENT_COLUMNS))
    if feature_set == "base_collab":
        return list(dict.fromkeys(COMPONENT_BASE_FEATURE_COLUMNS + COLLAB_COMPONENT_COLUMNS))
    if feature_set == "base_short_long":
        return list(
            dict.fromkeys(
                COMPONENT_BASE_FEATURE_COLUMNS
                + PATH_FEATURE_COLUMNS
                + SHORT_COMPONENT_COLUMNS
                + LONG_COMPONENT_COLUMNS
                + ["agent_valid", "confidence", "agent_click_tendency", "agent_tendency_centered",
                   "confidence_x_tendency", "base_x_agent"]
                + DECISION_FEATURE_COLUMNS
            )
        )
    if feature_set == "base_short_collab":
        return list(
            dict.fromkeys(
                COMPONENT_BASE_FEATURE_COLUMNS
                + SHORT_COMPONENT_COLUMNS
                + COLLAB_COMPONENT_COLUMNS
            )
        )
    if feature_set == "base_long_collab":
        return list(
            dict.fromkeys(
                COMPONENT_BASE_FEATURE_COLUMNS
                + LONG_COMPONENT_COLUMNS
                + COLLAB_COMPONENT_COLUMNS
            )
        )
    raise ValueError(
        f"Unsupported feature_set: {feature_set}. "
        "Expected base_only, base_path, base_agent, full, w_o_short, "
        "w_o_long, w_o_collab, full_conservative, base_short, base_long, "
        "base_collab, base_short_long, base_short_collab, or base_long_collab."
    )
