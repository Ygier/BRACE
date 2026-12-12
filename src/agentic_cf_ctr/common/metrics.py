"""Common binary CTR metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _as_arrays(y_true: Any, y_score: Any) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(y_true, dtype=float)
    scores = np.asarray(y_score, dtype=float)
    if labels.shape[0] != scores.shape[0]:
        raise ValueError("y_true and y_score must have the same length.")
    if labels.size == 0:
        raise ValueError("y_true and y_score must not be empty.")
    return labels, scores


def compute_auc(y_true: Any, y_score: Any) -> float:
    """Compute ROC AUC for binary labels, returning nan for single-class input."""
    labels, scores = _as_arrays(y_true, y_score)
    positives = labels == 1
    negatives = labels == 0
    n_pos = int(positives.sum())
    n_neg = int(negatives.sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan

    order = np.argsort(scores)
    sorted_scores = scores[order]
    ranks = np.empty_like(scores, dtype=float)

    start = 0
    while start < len(sorted_scores):
        end = start + 1
        while end < len(sorted_scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end

    positive_rank_sum = ranks[positives].sum()
    return float((positive_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_logloss(y_true: Any, y_score: Any) -> float:
    """Compute clipped binary log loss."""
    labels, scores = _as_arrays(y_true, y_score)
    clipped_scores = np.clip(scores, 1e-15, 1.0 - 1e-15)
    loss = -(labels * np.log(clipped_scores) + (1.0 - labels) * np.log(1.0 - clipped_scores))
    return float(np.mean(loss))


def compute_accuracy(y_true: Any, y_score: Any, threshold: float = 0.5) -> float:
    """Compute binary accuracy by thresholding probability scores."""
    labels, scores = _as_arrays(y_true, y_score)
    predictions = (scores >= threshold).astype(int)
    return float(np.mean(predictions == labels.astype(int)))


def compute_f1(y_true: Any, y_score: Any, threshold: float = 0.5) -> float:
    """Compute binary F1 by thresholding probability scores."""
    labels, scores = _as_arrays(y_true, y_score)
    predictions = (scores >= threshold).astype(int)
    true_labels = labels.astype(int)

    tp = int(((predictions == 1) & (true_labels == 1)).sum())
    fp = int(((predictions == 1) & (true_labels == 0)).sum())
    fn = int(((predictions == 0) & (true_labels == 1)).sum())

    denominator = 2 * tp + fp + fn
    if denominator == 0:
        return 0.0
    return float((2 * tp) / denominator)


def compute_binary_metrics(y_true: Any, y_score: Any, threshold: float = 0.5) -> dict[str, float]:
    """Compute standard binary CTR metrics."""
    return {
        "auc": compute_auc(y_true, y_score),
        "logloss": compute_logloss(y_true, y_score),
        "accuracy": compute_accuracy(y_true, y_score, threshold=threshold),
        "f1": compute_f1(y_true, y_score, threshold=threshold),
    }
