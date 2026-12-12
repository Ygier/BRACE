"""Factory for Base CTR backends."""

from __future__ import annotations

from typing import Any

import pandas as pd

from agentic_cf_ctr.models.base_ctr.base import BaseCTRBackend
from agentic_cf_ctr.models.base_ctr.predictor import predict_base_ctr
from agentic_cf_ctr.models.base_ctr.model_factory import SUPPORTED_BASE_CTR_MODELS
from agentic_cf_ctr.models.base_ctr.trainer import train_base_ctr


class CustomDeepFMBackend(BaseCTRBackend):
    """Custom PyTorch Base CTR backend for all supported local backbones."""

    def train(self, config: dict[str, Any]) -> dict[str, Any]:
        return train_base_ctr(config)

    def predict(self, config: dict[str, Any], split: str) -> pd.DataFrame:
        return predict_base_ctr(config, split)


def get_base_ctr_backend(config: dict[str, Any]) -> BaseCTRBackend:
    """Return the configured Base CTR backend."""
    backend = config.get("backend", "custom_deepfm")
    if backend == "custom_deepfm":
        model_name = str(config.get("model_name", "deepfm")).lower()
        if model_name not in SUPPORTED_BASE_CTR_MODELS:
            raise ValueError(
                f"Unsupported base CTR model_name: {model_name}. "
                f"Expected one of {sorted(SUPPORTED_BASE_CTR_MODELS)}."
            )
        return CustomDeepFMBackend()
    if backend == "fuxictr":
        raise NotImplementedError(
            "backend='fuxictr' is reserved for a future FuxiCTR adapter and is not implemented yet."
        )
    raise ValueError(f"Unsupported Base CTR backend: {backend}")
