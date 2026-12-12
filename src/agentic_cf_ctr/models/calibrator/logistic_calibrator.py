"""Sklearn LogisticRegression calibrator."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from agentic_cf_ctr.common.io_utils import ensure_dir


class LogisticCalibrator:
    """Lightweight probabilistic calibrator for fusion features."""

    def __init__(
        self,
        *,
        class_weight: str | None = None,
        max_iter: int = 1000,
        random_seed: int = 2026,
    ) -> None:
        if class_weight not in {None, "balanced"}:
            raise ValueError("class_weight must be None or 'balanced'.")
        self.model = LogisticRegression(
            class_weight=class_weight,
            max_iter=int(max_iter),
            random_state=int(random_seed),
        )

    def fit(self, X: Any, y: Any, sample_weight: Any | None = None) -> "LogisticCalibrator":
        labels = np.asarray(y, dtype=int)
        if labels.size == 0:
            raise ValueError("Cannot fit LogisticCalibrator on empty data.")
        if np.unique(labels).size < 2:
            raise ValueError("LogisticCalibrator requires both positive and negative labels.")
        self.model.fit(X, labels, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        scores = self.model.predict_proba(X)[:, 1]
        return np.clip(scores.astype(float), 0.0, 1.0)

    def save(self, path: str | Path) -> None:
        checkpoint_path = Path(path)
        ensure_dir(checkpoint_path.parent)
        with checkpoint_path.open("wb") as file:
            pickle.dump(self, file)

    @classmethod
    def load(cls, path: str | Path) -> "LogisticCalibrator":
        checkpoint_path = Path(path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Logistic calibrator checkpoint not found: {checkpoint_path}")
        with checkpoint_path.open("rb") as file:
            model = pickle.load(file)
        if not isinstance(model, cls):
            raise TypeError(f"Checkpoint does not contain a LogisticCalibrator: {checkpoint_path}")
        return model


def checkpoint_path(config: dict[str, Any], feature_set: str) -> Path:
    checkpoint_dir = Path(config["paths"]["checkpoint_dir"])
    return checkpoint_dir / f"logistic_calibrator_{feature_set}.pkl"
