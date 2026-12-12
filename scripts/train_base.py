"""Train DeepFM and write base CTR predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import load_yaml_config, resolve_path
from agentic_cf_ctr.models.base_ctr.factory import get_base_ctr_backend


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and predict the DeepFM base CTR model.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke_test.yaml"))
    return parser.parse_args()


def _base_config(config: dict) -> dict:
    paths = config["paths"]
    base = config.get("base_ctr", {})
    if int(list(base.get("hidden_units", [16, 8]))[-1]) > 32:
        raise ValueError("The calibration feature schema supports at most 32 hidden coordinates; extend HIDDEN_COLUMNS for larger backbones.")
    processed_dir = resolve_path(paths["processed_dir"])
    checkpoint_dir = resolve_path(paths["checkpoint_dir"])
    prediction_dir = resolve_path(paths["prediction_dir"])
    return {
        "dataset_name": config["dataset"]["name"],
        "backend": "custom_deepfm",
        "model_name": "deepfm",
        "seed": int(config.get("seed", 2026)),
        "embedding_dim": int(base.get("embedding_dim", 8)),
        "hidden_units": list(base.get("hidden_units", [16, 8])),
        "dropout": float(base.get("dropout", 0.1)),
        "learning_rate": float(base.get("learning_rate", 0.01)),
        "batch_size": int(base.get("batch_size", 16)),
        "epochs": int(base.get("epochs", 3)),
        "patience": int(base.get("patience", 3)),
        "max_history_len": int(base.get("max_history_len", 20)),
        "device": base.get("device", "cpu"),
        "show_progress": bool(base.get("show_progress", False)),
        "monitor_metric": base.get("monitor_metric", "logloss"),
        "train_path": str(processed_dir / "train_base_samples.parquet"),
        "calib_train_path": str(processed_dir / "calib_train_samples.parquet"),
        "val_path": str(processed_dir / "val_samples.parquet"),
        "test_path": str(processed_dir / "test_samples.parquet"),
        "feature_vocab_path": str(processed_dir / "feature_vocab.json"),
        "checkpoint_path": str(checkpoint_dir / "deepfm.pt"),
        "calib_train_prediction_path": str(prediction_dir / "base_calib_train_predictions.parquet"),
        "val_prediction_path": str(prediction_dir / "base_val_predictions.parquet"),
        "test_prediction_path": str(prediction_dir / "base_test_predictions.parquet"),
    }


def main() -> None:
    config = load_yaml_config(parse_args().config)
    base_config = _base_config(config)
    backend = get_base_ctr_backend(base_config)
    result = backend.train(base_config)
    print(f"Base CTR training finished: {result}")
    for split in ["calib_train", "val", "test"]:
        predictions = backend.predict(base_config, split)
        print(f"Base CTR predictions for {split}: {len(predictions)} rows")


if __name__ == "__main__":
    main()
