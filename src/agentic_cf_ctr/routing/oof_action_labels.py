"""K-fold out-of-fold action utility labels for BRACE routing.

This module constructs router labels from ``calib_train`` only:

1. split calibration samples into K folds;
2. train action-specific calibrators on K-1 folds;
3. predict each held-out fold;
4. compare held-out BCE reductions against the base-only action;
5. assign an oracle action from ``base_only``, ``light_agent``, and
   ``full_agent``.

Validation and test examples must never be passed to this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold


ACTIONS = ["base_only", "light_agent", "full_agent"]
ACTION_SCORE_COLUMNS = {
    "base_only": "score_base",
    "light_agent": "score_light",
    "full_agent": "score_full",
}
UTILITY_COLUMNS = {
    "base_only": "utility_base",
    "light_agent": "utility_light",
    "full_agent": "utility_full",
}


@dataclass(frozen=True)
class OOFActionLabelConfig:
    """Configuration for out-of-fold action-label construction."""

    n_splits: int = 5
    random_seed: int = 2026
    margin: float = 0.0
    cost_base: float = 0.0
    cost_light: float = 1.0
    cost_full: float = 2.0
    lambda_cost: float = 0.0
    max_iter: int = 1000


class _ConstantProbabilityModel:
    """Fallback when a training fold contains a single class."""

    def __init__(self, probability: float) -> None:
        self.probability = float(np.clip(probability, 1e-6, 1.0 - 1e-6))

    def fit(self, features: pd.DataFrame, labels: pd.Series) -> "_ConstantProbabilityModel":
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        n_rows = len(features)
        probs = np.full(n_rows, self.probability, dtype=float)
        return np.column_stack([1.0 - probs, probs])


def _as_config(config: OOFActionLabelConfig | dict[str, Any] | None) -> OOFActionLabelConfig:
    if config is None:
        return OOFActionLabelConfig()
    if isinstance(config, OOFActionLabelConfig):
        return config
    allowed = set(OOFActionLabelConfig.__dataclass_fields__)
    return OOFActionLabelConfig(**{key: value for key, value in config.items() if key in allowed})


def _bce(labels: pd.Series | np.ndarray, scores: pd.Series | np.ndarray) -> np.ndarray:
    y = np.asarray(labels, dtype=float)
    p = np.clip(np.asarray(scores, dtype=float), 1e-15, 1.0 - 1e-15)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def _make_model(y_train: pd.Series, max_iter: int) -> Any:
    if y_train.nunique() < 2:
        return _ConstantProbabilityModel(float(y_train.mean()))
    # Match the final LogisticCalibrator family and feature scaling exactly.
    return LogisticRegression(max_iter=max_iter, random_state=2026)


def _splitter(labels: pd.Series, n_splits: int, random_seed: int) -> Any:
    n_rows = len(labels)
    if n_rows < 2:
        raise ValueError("At least two calibration rows are required for OOF labels.")
    n_splits = max(2, min(int(n_splits), n_rows))
    class_counts = labels.value_counts()
    if len(class_counts) >= 2 and int(class_counts.min()) >= n_splits:
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_seed)


def build_oof_action_labels(
    calib_train: pd.DataFrame,
    *,
    action_feature_columns: dict[str, list[str]],
    config: OOFActionLabelConfig | dict[str, Any] | None = None,
    sample_id_column: str = "sample_id",
    label_column: str = "label",
    base_score_column: str = "base_score",
) -> pd.DataFrame:
    """Build out-of-fold action predictions and router labels.

    Parameters
    ----------
    calib_train:
        Calibration-training rows only. The caller is responsible for keeping
        validation/test rows out of this dataframe.
    action_feature_columns:
        Mapping for ``light_agent`` and ``full_agent`` feature columns. The
        ``base_only`` action always reuses ``base_score_column`` directly.
    config:
        OOFActionLabelConfig or a compatible dictionary.
    """
    cfg = _as_config(config)
    required = {sample_id_column, label_column, base_score_column}
    missing = required - set(calib_train.columns)
    if missing:
        raise ValueError(f"calib_train is missing required columns: {sorted(missing)}")

    for action in ["light_agent", "full_agent"]:
        if action not in action_feature_columns:
            raise ValueError(f"Missing action_feature_columns for {action}.")
        missing_features = set(action_feature_columns[action]) - set(calib_train.columns)
        if missing_features:
            raise ValueError(f"{action} features are missing columns: {sorted(missing_features)}")

    df = calib_train.copy().reset_index(drop=True)
    df[sample_id_column] = df[sample_id_column].astype(str)
    labels = pd.to_numeric(df[label_column], errors="coerce").fillna(0).astype(int)
    base_scores = pd.to_numeric(df[base_score_column], errors="coerce").fillna(0.5).clip(0.0, 1.0)

    df["score_base"] = base_scores.astype(float)
    df["score_light"] = np.nan
    df["score_full"] = np.nan
    df["oof_fold"] = -1

    splitter = _splitter(labels, cfg.n_splits, cfg.random_seed)
    split_iter = splitter.split(df, labels) if isinstance(splitter, StratifiedKFold) else splitter.split(df)

    for fold_id, (train_idx, heldout_idx) in enumerate(split_iter):
        y_train = labels.iloc[train_idx]
        for action, score_column in [("light_agent", "score_light"), ("full_agent", "score_full")]:
            features = action_feature_columns[action]
            model = _make_model(y_train, cfg.max_iter)
            model.fit(df.iloc[train_idx][features], y_train)
            heldout_scores = model.predict_proba(df.iloc[heldout_idx][features])[:, 1]
            df.loc[heldout_idx, score_column] = np.clip(heldout_scores, 0.0, 1.0)
        df.loc[heldout_idx, "oof_fold"] = int(fold_id)

    for column in ["score_light", "score_full"]:
        if df[column].isna().any():
            raise RuntimeError(f"OOF prediction column contains missing values: {column}")

    df["loss_base"] = _bce(labels, df["score_base"])
    df["loss_light"] = _bce(labels, df["score_light"])
    df["loss_full"] = _bce(labels, df["score_full"])

    costs = {
        "base_only": cfg.cost_base,
        "light_agent": cfg.cost_light,
        "full_agent": cfg.cost_full,
    }
    for action in ACTIONS:
        loss_column = "loss_" + ("base" if action == "base_only" else action.split("_")[0])
        df[UTILITY_COLUMNS[action]] = (
            df["loss_base"] - df[loss_column] - float(cfg.lambda_cost) * float(costs[action])
        )

    utility_frame = pd.DataFrame(
        {
            action: df[UTILITY_COLUMNS[action]]
            for action in ACTIONS
        }
    )
    best_action = utility_frame.idxmax(axis=1)
    best_utility = utility_frame.max(axis=1)
    base_utility = utility_frame["base_only"]
    df["route_action_label"] = np.where(
        (best_action != "base_only") & ((best_utility - base_utility) < cfg.margin),
        "base_only",
        best_action,
    )
    df["best_utility_gap_over_base"] = best_utility - base_utility
    return df


def action_distribution(labels: pd.Series) -> dict[str, dict[str, float | int]]:
    """Return a compact action distribution summary."""
    total = int(len(labels))
    counts = labels.value_counts().to_dict()
    return {
        action: {
            "count": int(counts.get(action, 0)),
            "ratio": float(counts.get(action, 0) / total) if total else 0.0,
        }
        for action in ACTIONS
    }
