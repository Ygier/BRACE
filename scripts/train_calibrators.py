"""Train light-agent and full-agent action calibrators."""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import load_yaml_config, resolve_path
from agentic_cf_ctr.models.calibrator.feature_builder import build_fusion_features, get_feature_columns
from agentic_cf_ctr.models.calibrator.logistic_calibrator import LogisticCalibrator, checkpoint_path


ACTION_FEATURE_SETS = {
    "light_agent": "base_short_long",
    "full_agent": "full",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BRACE action-specific calibrators.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke_test.yaml"))
    return parser.parse_args()


def _calibrator_config(config: dict, action: str = "full_agent") -> dict:
    paths = config["paths"]
    prediction_dir = resolve_path(paths["prediction_dir"])
    agent_dir = resolve_path(paths["agent_output_dir"])
    checkpoint_dir = resolve_path(paths["checkpoint_dir"])
    report_dir = resolve_path(paths["report_dir"])
    return {
        "dataset_name": config["dataset"]["name"],
        "paths": {
            "calib_train_base_predictions": str(prediction_dir / "base_calib_train_predictions.parquet"),
            "calib_train_routed_samples": str(prediction_dir / "calib_train_routed_samples.parquet"),
            "calib_train_agent_evidence": str(agent_dir / f"calib_train_{action}_evidence.jsonl"),
            "checkpoint_dir": str(checkpoint_dir),
            "prediction_dir": str(prediction_dir),
            "report_dir": str(report_dir),
        },
        "training": {
            "model_type": "logistic",
            "random_seed": int(config.get("seed", 2026)),
            "sample_weight_mode": None,
            "class_weight": None,
            "max_iter": int(config.get("calibrator", {}).get("max_iter", 1000)),
        },
    }


def main() -> None:
    config = load_yaml_config(parse_args().config)
    for action, feature_set in ACTION_FEATURE_SETS.items():
        c = _calibrator_config(config, action)
        features = build_fusion_features("calib_train", c, feature_set)
        model = LogisticCalibrator(max_iter=int(config.get("calibrator", {}).get("max_iter", 1000)),
                                   random_seed=int(config.get("seed", 2026)))
        model.fit(features[get_feature_columns(feature_set)], features["label"])
        model.save(checkpoint_path(c, feature_set))
        print(f"Fitted {action} calibrator on calib_train only")


if __name__ == "__main__":
    main()
