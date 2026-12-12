"""Base CTR uncertainty features for rule-based routing."""

from __future__ import annotations

import math


def _clip_probability(base_score: float) -> float:
    return min(max(float(base_score), 1e-6), 1.0 - 1e-6)


def entropy_uncertainty(base_score: float) -> float:
    """Normalized Bernoulli entropy in [0, 1]."""
    p = _clip_probability(base_score)
    entropy = -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))
    return float(entropy / math.log(2.0))


def margin_uncertainty(base_score: float) -> float:
    """Margin uncertainty, highest at p=0.5 and lowest near 0 or 1."""
    p = _clip_probability(base_score)
    uncertainty = 1.0 - abs(p - 0.5) * 2.0
    return float(min(max(uncertainty, 0.0), 1.0))
