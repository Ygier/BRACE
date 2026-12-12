"""Prediction utilities for custom PyTorch Base CTR models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader

from agentic_cf_ctr.common.io_utils import write_parquet
from agentic_cf_ctr.models.base_ctr.dataset import (
    BaseCTRDataset,
    CTRFeatureEncoder,
    base_ctr_collate_fn,
)
from agentic_cf_ctr.models.base_ctr.model_factory import build_base_ctr_model, normalize_model_name
from agentic_cf_ctr.models.base_ctr.trainer import _device_from_config, _move_batch_to_device, _progress


PREDICTION_COLUMNS = [
    "sample_id",
    "user_id",
    "candidate_item_id",
    "label",
    "base_score",
    "base_logit",
]


def _split_path(config: dict[str, Any], split: str) -> str:
    if split == "train":
        return config["train_path"]
    if split == "calib_train":
        return config["calib_train_path"]
    if split == "val":
        return config["val_path"]
    if split == "test":
        return config["test_path"]
    raise ValueError(f"Unsupported prediction split: {split}. Expected train, calib_train, val, or test.")


def _prediction_path(config: dict[str, Any], split: str) -> str:
    if split == "train":
        return config["train_prediction_path"]
    if split == "calib_train":
        return config["calib_train_prediction_path"]
    if split == "val":
        return config["val_prediction_path"]
    if split == "test":
        return config["test_prediction_path"]
    raise ValueError(f"Unsupported prediction split: {split}. Expected train, calib_train, val, or test.")


def predict_base_ctr(config: dict[str, Any], split: str) -> pd.DataFrame:
    """Load a trained Base CTR checkpoint and write predictions."""
    device = _device_from_config(config)
    checkpoint_path = Path(config["checkpoint_path"])
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Base CTR checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    encoder = CTRFeatureEncoder.from_dict(checkpoint["encoder"])
    model_config = checkpoint.get("config", config)
    model_config = {**config, **model_config}
    model_config["model_name"] = checkpoint.get("model_name", model_config.get("model_name", "deepfm"))
    model_name = normalize_model_name(model_config)
    dataset = BaseCTRDataset(
        _split_path(config, split),
        feature_vocab=config["feature_vocab_path"],
        encoder=encoder,
        max_history_len=int(model_config.get("max_history_len", config.get("max_history_len", 50))),
    )
    data_loader = DataLoader(
        dataset,
        batch_size=int(config.get("batch_size", 256)),
        shuffle=False,
        collate_fn=base_ctr_collate_fn,
    )

    model = build_base_ctr_model(
        feature_cardinalities=checkpoint["feature_cardinalities"],
        config=model_config,
    ).to(device)
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except RuntimeError as exc:
        raise RuntimeError(
            f"Failed to load {model_name} checkpoint: {checkpoint_path}. "
            "The checkpoint must match the configured backbone. "
            "Run scripts/train_base.py before prediction."
        ) from exc
    model.eval()

    records: list[dict[str, Any]] = []
    show_progress = bool(config.get("show_progress", True))
    with torch.no_grad():
        for batch in _progress(
            data_loader,
            enabled=show_progress,
            desc=f"Predict {split}",
            leave=True,
        ):
            device_batch = _move_batch_to_device(batch, device)
            outputs = model(device_batch)
            scores = outputs["score"].detach().cpu().numpy().tolist()
            logits = outputs["logit"].detach().cpu().numpy().tolist()
            labels = batch["label"].detach().cpu().numpy().astype(int).tolist()
            hidden = outputs["hidden"].detach().cpu().numpy().tolist()
            for index, sample_id in enumerate(batch["sample_id"]):
                records.append(
                    {
                        "sample_id": sample_id,
                        "user_id": batch["raw_user_id"][index],
                        "candidate_item_id": batch["raw_candidate_item_id"][index],
                        "label": labels[index],
                        "base_score": float(scores[index]),
                        "base_logit": float(logits[index]),
                        **{f"base_hidden_{j}": float(value) for j, value in enumerate(hidden[index])},
                    }
                )

    predictions_df = pd.DataFrame(records)
    write_parquet(predictions_df, _prediction_path(config, split))
    return predictions_df


def predict_deepfm(config: dict[str, Any], split: str) -> pd.DataFrame:
    """Generate DeepFM CTR predictions."""
    return predict_base_ctr(config, split)
