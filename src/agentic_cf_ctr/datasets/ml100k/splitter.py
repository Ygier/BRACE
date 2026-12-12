"""Temporal split helpers for ML100K artifacts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


SCHEME_B_NAME = "scheme_b_70_10_10_10"
SCHEME_B_USERWISE_NAME = "scheme_b_userwise_train_internal"
SCHEME_B_RATIOS = {
    "train_base": 0.7,
    "calib_train": 0.1,
    "val": 0.1,
    "test": 0.1,
}


def temporal_split(
    interactions_df: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split rows by global timestamp order into train, validation, and test sets."""
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-8:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum}.")
    if "timestamp" not in interactions_df.columns:
        raise ValueError("temporal_split requires a timestamp column.")

    sorted_df = interactions_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    n_rows = len(sorted_df)
    train_end = int(n_rows * train_ratio)
    val_end = train_end + int(n_rows * val_ratio)

    train_df = sorted_df.iloc[:train_end].reset_index(drop=True)
    val_df = sorted_df.iloc[train_end:val_end].reset_index(drop=True)
    test_df = sorted_df.iloc[val_end:].reset_index(drop=True)
    return train_df, val_df, test_df


def temporal_split_scheme_b(
    samples_df: pd.DataFrame,
    scheme: str = SCHEME_B_NAME,
) -> dict[str, pd.DataFrame]:
    """Split samples by global timestamp into train_base/calib_train/val/test."""
    if scheme != SCHEME_B_NAME:
        raise ValueError(f"Unsupported split scheme: {scheme}. Expected {SCHEME_B_NAME}.")
    if "timestamp" not in samples_df.columns:
        raise ValueError("temporal_split_scheme_b requires a timestamp column.")

    sorted_df = samples_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    n_rows = len(sorted_df)
    train_base_end = int(n_rows * SCHEME_B_RATIOS["train_base"])
    calib_train_end = train_base_end + int(n_rows * SCHEME_B_RATIOS["calib_train"])
    val_end = calib_train_end + int(n_rows * SCHEME_B_RATIOS["val"])

    return {
        "train_base": sorted_df.iloc[:train_base_end].reset_index(drop=True),
        "calib_train": sorted_df.iloc[train_base_end:calib_train_end].reset_index(drop=True),
        "val": sorted_df.iloc[calib_train_end:val_end].reset_index(drop=True),
        "test": sorted_df.iloc[val_end:].reset_index(drop=True),
    }


def temporal_split_train_userwise(
    train_samples_df: pd.DataFrame,
    calib_ratio: float = 0.15,
    min_user_train_samples: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split an existing train split into train_base/calib_train per user timeline."""
    if not 0.0 < calib_ratio < 1.0:
        raise ValueError("calib_ratio must be between 0 and 1.")
    if min_user_train_samples < 1:
        raise ValueError("min_user_train_samples must be positive.")
    required_columns = {"user_id", "timestamp"}
    missing = required_columns - set(train_samples_df.columns)
    if missing:
        raise ValueError(f"train_samples_df is missing required columns: {sorted(missing)}")

    train_parts: list[pd.DataFrame] = []
    calib_parts: list[pd.DataFrame] = []
    order_column = "_scheme_b_original_order"
    work_df = train_samples_df.copy()
    work_df[order_column] = np.arange(len(work_df))
    stable_sort_columns = ["timestamp", order_column]

    for _user_id, group in work_df.groupby("user_id", sort=False):
        sorted_group = group.sort_values(stable_sort_columns, kind="mergesort")
        if len(sorted_group) < min_user_train_samples:
            train_parts.append(sorted_group)
            continue

        train_count = int(len(sorted_group) * (1.0 - calib_ratio))
        train_count = max(1, min(train_count, len(sorted_group) - 1))

        boundary_timestamp = sorted_group.iloc[train_count]["timestamp"]
        train_side_timestamp = sorted_group.iloc[train_count - 1]["timestamp"]
        if train_side_timestamp == boundary_timestamp:
            while train_count < len(sorted_group) and sorted_group.iloc[train_count]["timestamp"] == boundary_timestamp:
                train_count += 1

        train_parts.append(sorted_group.iloc[:train_count])
        if train_count < len(sorted_group):
            calib_parts.append(sorted_group.iloc[train_count:])

    train_base = (
        pd.concat(train_parts, ignore_index=True)
        if train_parts
        else work_df.iloc[:0].copy()
    )
    calib_train = (
        pd.concat(calib_parts, ignore_index=True)
        if calib_parts
        else work_df.iloc[:0].copy()
    )
    train_base = train_base.drop(columns=[order_column], errors="ignore")
    calib_train = calib_train.drop(columns=[order_column], errors="ignore")
    sort_columns = ["timestamp", "user_id"]
    if "sample_id" in train_samples_df.columns:
        sort_columns.append("sample_id")
    return (
        train_base.sort_values(sort_columns, kind="mergesort").reset_index(drop=True),
        calib_train.sort_values(sort_columns, kind="mergesort").reset_index(drop=True),
    )


def _history_lengths(samples_df: pd.DataFrame) -> pd.Series:
    if "user_history_item_ids" not in samples_df.columns:
        return pd.Series([0] * len(samples_df), dtype=float)
    return samples_df["user_history_item_ids"].apply(
        lambda value: len(value) if isinstance(value, (list, tuple, np.ndarray)) else 0
    )


def _json_number(value: Any) -> int | float | None:
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _split_stats(name: str, split_df: pd.DataFrame, total_rows: int) -> dict[str, Any]:
    history_lens = _history_lengths(split_df)
    num_rows = int(len(split_df))
    positive_count = int(split_df["label"].sum()) if "label" in split_df.columns else 0
    negative_count = int(num_rows - positive_count)
    candidate_year = pd.to_numeric(split_df.get("candidate_year"), errors="coerce")

    return {
        "split": name,
        "num_samples": num_rows,
        "ratio": 0.0 if total_rows == 0 else num_rows / total_rows,
        "num_users": int(split_df["user_id"].nunique()) if "user_id" in split_df.columns else 0,
        "num_items": int(split_df["candidate_item_id"].nunique()) if "candidate_item_id" in split_df.columns else 0,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "positive_ratio": 0.0 if num_rows == 0 else positive_count / num_rows,
        "avg_history_len": 0.0 if num_rows == 0 else float(history_lens.mean()),
        "median_history_len": 0.0 if num_rows == 0 else float(history_lens.median()),
        "zero_history_count": int((history_lens == 0).sum()),
        "zero_history_ratio": 0.0 if num_rows == 0 else float((history_lens == 0).mean()),
        "avg_candidate_year": None if candidate_year.dropna().empty else float(candidate_year.mean()),
        "timestamp_min": _json_number(split_df["timestamp"].min()) if num_rows else None,
        "timestamp_max": _json_number(split_df["timestamp"].max()) if num_rows else None,
    }


def _history_distribution(split_df: pd.DataFrame) -> dict[str, float]:
    history_lens = _history_lengths(split_df)
    if len(history_lens) == 0:
        return {
            "avg_history_len": 0.0,
            "p25_history_len": 0.0,
            "p50_history_len": 0.0,
            "p75_history_len": 0.0,
            "p90_history_len": 0.0,
            "zero_history_ratio": 0.0,
        }
    return {
        "avg_history_len": float(history_lens.mean()),
        "p25_history_len": float(history_lens.quantile(0.25)),
        "p50_history_len": float(history_lens.quantile(0.50)),
        "p75_history_len": float(history_lens.quantile(0.75)),
        "p90_history_len": float(history_lens.quantile(0.90)),
        "zero_history_ratio": float((history_lens == 0).mean()),
    }


def _unseen_ratio(target_values: pd.Series, base_values: pd.Series) -> dict[str, Any]:
    base_set = set(base_values.dropna().tolist())
    target_set = set(target_values.dropna().tolist())
    unseen = target_set - base_set
    return {
        "count": int(len(unseen)),
        "ratio": 0.0 if not target_set else len(unseen) / len(target_set),
    }


def _time_order_checks(splits: dict[str, pd.DataFrame]) -> dict[str, bool]:
    def _max(name: str) -> Any:
        df = splits[name]
        return None if df.empty else df["timestamp"].max()

    def _min(name: str) -> Any:
        df = splits[name]
        return None if df.empty else df["timestamp"].min()

    checks: dict[str, bool] = {}
    for left, right in [("train_base", "calib_train"), ("calib_train", "val"), ("val", "test")]:
        left_max = _max(left)
        right_min = _min(right)
        checks[f"{left}_max_le_{right}_min"] = bool(
            left_max is not None and right_min is not None and left_max <= right_min
        )
    return checks


def build_scheme_b_split_report(
    splits: dict[str, pd.DataFrame],
    scheme: str = SCHEME_B_NAME,
) -> dict[str, Any]:
    """Build diagnostics for scheme B temporal splits."""
    required_splits = ["train_base", "calib_train", "val", "test"]
    missing = [name for name in required_splits if name not in splits]
    if missing:
        raise ValueError(f"Missing scheme B splits: {missing}")

    total_samples = int(sum(len(splits[name]) for name in required_splits))
    split_stats = {
        name: _split_stats(name, splits[name], total_samples)
        for name in required_splits
    }
    time_checks = _time_order_checks(splits)

    train_base = splits["train_base"]
    coverage: dict[str, Any] = {}
    for name in ["calib_train", "val", "test"]:
        coverage[f"{name}_users_unseen_in_train_base"] = _unseen_ratio(
            splits[name]["user_id"],
            train_base["user_id"],
        )
        coverage[f"{name}_items_unseen_in_train_base"] = _unseen_ratio(
            splits[name]["candidate_item_id"],
            train_base["candidate_item_id"],
        )

    label_ratios = {
        name: split_stats[name]["positive_ratio"]
        for name in required_splits
    }
    history_distribution = {
        name: _history_distribution(splits[name])
        for name in required_splits
    }

    warnings: list[str] = []
    train_positive_ratio = label_ratios["train_base"]
    for name in ["calib_train", "val", "test"]:
        if abs(label_ratios[name] - train_positive_ratio) > 0.10:
            warnings.append(
                f"{name} positive_ratio differs from train_base by more than 0.10."
            )

    for name in ["val", "test"]:
        user_ratio = coverage[f"{name}_users_unseen_in_train_base"]["ratio"]
        item_ratio = coverage[f"{name}_items_unseen_in_train_base"]["ratio"]
        if user_ratio > 0.05:
            warnings.append(f"{name} unseen user ratio exceeds 0.05.")
        if item_ratio > 0.10:
            warnings.append(f"{name} unseen item ratio exceeds 0.10.")

    for name in required_splits:
        if split_stats[name]["zero_history_ratio"] > 0.20:
            warnings.append(f"{name} zero_history_ratio exceeds 0.20.")

    if not all(time_checks.values()):
        warnings.append("Timestamp order check failed.")
    if split_stats["calib_train"]["num_samples"] < 100:
        warnings.append("calib_train sample count may be too small.")
    for name in ["val", "test"]:
        if split_stats[name]["num_samples"] < 100:
            warnings.append(f"{name} sample count may be too small.")

    return {
        "total_samples": total_samples,
        "split_scheme": scheme,
        "split_ratios": dict(SCHEME_B_RATIOS),
        "cf_graph_note": "For scheme B, build the CF graph only from train_base interactions/samples.",
        "timestamp_ranges": {
            name: {
                "timestamp_min": split_stats[name]["timestamp_min"],
                "timestamp_max": split_stats[name]["timestamp_max"],
            }
            for name in required_splits
        },
        "split_stats": split_stats,
        "time_order_checks": time_checks,
        "coverage": coverage,
        "label_positive_ratios": label_ratios,
        "history_length_distribution": history_distribution,
        "warnings": warnings,
    }


def _userwise_time_order_checks(
    train_base: pd.DataFrame,
    calib_train: pd.DataFrame,
) -> dict[str, Any]:
    if calib_train.empty:
        return {
            "all_calib_train_user_timestamps_after_train_base": True,
            "num_users_with_calib_train": 0,
            "num_user_order_violations": 0,
        }

    train_max_by_user = train_base.groupby("user_id")["timestamp"].max()
    violations = 0
    users_with_calib = 0
    for user_id, group in calib_train.groupby("user_id"):
        users_with_calib += 1
        train_max = train_max_by_user.get(user_id)
        if train_max is None or group["timestamp"].min() < train_max:
            violations += 1
    return {
        "all_calib_train_user_timestamps_after_train_base": violations == 0,
        "num_users_with_calib_train": int(users_with_calib),
        "num_user_order_violations": int(violations),
    }


def build_scheme_b_userwise_split_report(
    splits: dict[str, pd.DataFrame],
    *,
    calib_ratio: float,
    min_user_train_samples: int,
    scheme: str = SCHEME_B_USERWISE_NAME,
) -> dict[str, Any]:
    """Build diagnostics for user-wise train-internal scheme B splits."""
    required_splits = ["train_base", "calib_train", "val", "test"]
    missing = [name for name in required_splits if name not in splits]
    if missing:
        raise ValueError(f"Missing scheme B user-wise splits: {missing}")

    total_samples = int(sum(len(splits[name]) for name in required_splits))
    split_stats = {
        name: _split_stats(name, splits[name], total_samples)
        for name in required_splits
    }
    train_base = splits["train_base"]
    coverage: dict[str, Any] = {}
    for name in ["calib_train", "val", "test"]:
        coverage[f"{name}_users_unseen_in_train_base"] = _unseen_ratio(
            splits[name]["user_id"],
            train_base["user_id"],
        )
        coverage[f"{name}_items_unseen_in_train_base"] = _unseen_ratio(
            splits[name]["candidate_item_id"],
            train_base["candidate_item_id"],
        )

    label_ratios = {
        name: split_stats[name]["positive_ratio"]
        for name in required_splits
    }
    history_distribution = {
        name: _history_distribution(splits[name])
        for name in required_splits
    }
    userwise_time_checks = _userwise_time_order_checks(
        splits["train_base"],
        splits["calib_train"],
    )

    warnings: list[str] = []
    train_positive_ratio = label_ratios["train_base"]
    for name in ["calib_train", "val", "test"]:
        if abs(label_ratios[name] - train_positive_ratio) > 0.10:
            warnings.append(
                f"{name} positive_ratio differs from train_base by more than 0.10."
            )

    for name in ["calib_train", "val", "test"]:
        user_ratio = coverage[f"{name}_users_unseen_in_train_base"]["ratio"]
        item_ratio = coverage[f"{name}_items_unseen_in_train_base"]["ratio"]
        if name in {"val", "test"} and user_ratio > 0.05:
            warnings.append(f"{name} unseen user ratio exceeds 0.05.")
        if name in {"val", "test"} and item_ratio > 0.10:
            warnings.append(f"{name} unseen item ratio exceeds 0.10.")
        if name == "calib_train" and user_ratio > 0.0:
            warnings.append("calib_train has users unseen in train_base.")

    for name in required_splits:
        if split_stats[name]["zero_history_ratio"] > 0.20:
            warnings.append(f"{name} zero_history_ratio exceeds 0.20.")

    if not userwise_time_checks["all_calib_train_user_timestamps_after_train_base"]:
        warnings.append("Per-user train_base/calib_train timestamp order check failed.")
    if split_stats["calib_train"]["num_samples"] < 100:
        warnings.append("calib_train sample count may be too small.")
    for name in ["val", "test"]:
        if split_stats[name]["num_samples"] < 100:
            warnings.append(f"{name} sample count may be too small.")

    return {
        "total_samples": total_samples,
        "split_scheme": scheme,
        "source_protocol": "Keep original val/test; split original train user-wise into train_base/calib_train.",
        "calib_ratio": float(calib_ratio),
        "min_user_train_samples": int(min_user_train_samples),
        "cf_graph_note": "For this scheme, build the CF graph only from train_base samples/interactions.",
        "timestamp_ranges": {
            name: {
                "timestamp_min": split_stats[name]["timestamp_min"],
                "timestamp_max": split_stats[name]["timestamp_max"],
            }
            for name in required_splits
        },
        "split_stats": split_stats,
        "userwise_time_order_checks": userwise_time_checks,
        "coverage": coverage,
        "label_positive_ratios": label_ratios,
        "history_length_distribution": history_distribution,
        "warnings": warnings,
    }
