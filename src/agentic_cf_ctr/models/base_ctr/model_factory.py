"""Factory helpers for the BRACE Base CTR backbone.

DeepFM is the CTR backbone used by the minimal reproduction pipeline.
"""

from __future__ import annotations

from typing import Any

from torch import nn

from agentic_cf_ctr.models.base_ctr.deepfm import DeepFM


SUPPORTED_BASE_CTR_MODELS = {"deepfm"}


def normalize_model_name(config: dict[str, Any] | None) -> str:
    """Return normalized base CTR model_name with DeepFM as the default."""
    model_name = str((config or {}).get("model_name", "deepfm")).lower()
    if model_name not in SUPPORTED_BASE_CTR_MODELS:
        raise ValueError(
            f"Unsupported base CTR model_name: {model_name}. "
            f"Expected one of {sorted(SUPPORTED_BASE_CTR_MODELS)}."
        )
    return model_name


def build_base_ctr_model(
    feature_cardinalities: dict[str, int],
    config: dict[str, Any] | None = None,
) -> nn.Module:
    """Instantiate a Base CTR PyTorch model from config['model_name']."""
    config = config or {}
    model_name = normalize_model_name(config)
    common_kwargs = {
        "feature_cardinalities": feature_cardinalities,
        "embedding_dim": int(config.get("embedding_dim", 16)),
        "hidden_units": list(config.get("hidden_units", [64, 32])),
        "dropout": float(config.get("dropout", 0.1)),
    }
    return DeepFM(**common_kwargs)
