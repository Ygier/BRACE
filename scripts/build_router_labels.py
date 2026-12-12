"""Build benefit-aware router labels from calib_train only."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from _common import load_yaml_config, resolve_path
from agentic_cf_ctr.common.io_utils import read_parquet, write_json, write_parquet
from agentic_cf_ctr.models.calibrator.feature_builder import build_fusion_features, get_feature_columns, PATH_FEATURE_COLUMNS
from agentic_cf_ctr.routing.oof_action_labels import action_distribution, build_oof_action_labels
from train_calibrators import _calibrator_config as action_calibrator_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build OOF router labels for BRACE.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke_test.yaml"))
    return parser.parse_args()


def _router_table_for_eval(action_scores: pd.DataFrame, routed: pd.DataFrame) -> pd.DataFrame:
    deployable_columns = [
        *PATH_FEATURE_COLUMNS,
        "sample_type",
        "sample_id",
        "base_uncertainty",
        "path_count",
        "support_path_count",
        "conflict_path_count",
        "path_conflict",
        "support_strength",
        "conflict_strength",
        "conflict_strength_ratio",
        "net_path_strength",
        "user_sparsity",
        "item_tailness",
        "candidate_title", "candidate_genres", "candidate_year",
        "user_history_item_ids", "user_history_labels", "user_history_timestamps",
        "top_cf_paths_text",
        *[f"base_hidden_{i}" for i in range(32)],
    ]
    deployable_columns = list(dict.fromkeys(deployable_columns))
    keep = [
        column
        for column in deployable_columns
        if column in routed.columns and (column == "sample_id" or column not in action_scores.columns)
    ]
    return action_scores.merge(routed[keep], on="sample_id", how="left")


def main() -> None:
    config = load_yaml_config(parse_args().config)
    paths = config["paths"]
    prediction_dir = resolve_path(paths["prediction_dir"])
    router_dir = resolve_path(paths["router_dir"])
    router_dir.mkdir(parents=True, exist_ok=True)
    router_cfg = config.get("oof_router_labels", {})

    calib_features = build_fusion_features("calib_train", action_calibrator_config(config, "full_agent"), feature_set="full")
    light_features = build_fusion_features("calib_train", action_calibrator_config(config, "light_agent"), feature_set="base_short_long").set_index("sample_id")
    light_columns = []
    for column in get_feature_columns("base_short_long"):
        name = "light_input_" + column
        calib_features[name] = calib_features["sample_id"].map(light_features[column])
        light_columns.append(name)
    oof_table = build_oof_action_labels(
        calib_features,
        action_feature_columns={
            "light_agent": light_columns,
            "full_agent": get_feature_columns("full"),
        },
        config=router_cfg,
        base_score_column="base_score",
    )
    routed = read_parquet(prediction_dir / "calib_train_routed_samples.parquet")
    oof_table = _router_table_for_eval(oof_table, routed)
    write_parquet(oof_table, router_dir / "router_calib_train_action_table_oof.parquet")

    report = {
        "note": "OOF router labels are constructed from calib_train only.",
        "num_calib_train_rows": int(len(oof_table)),
        "action_distribution": action_distribution(oof_table["route_action_label"]),
        "oof_config": router_cfg,
    }
    write_json(report, router_dir / "router_label_report.json")

    for split in ["val", "test"]:
        action_scores = read_parquet(prediction_dir / f"base_{split}_predictions.parquet")
        action_scores = action_scores.drop(columns=["label"]).rename(columns={"base_score": "score_base"})
        routed = read_parquet(prediction_dir / f"{split}_routed_samples.parquet")
        table = _router_table_for_eval(action_scores, routed)
        write_parquet(table, router_dir / f"router_{split}_action_table.parquet")
        print(f"{split}: wrote label-free pre-action table rows={len(table)}")

    print(f"OOF router labels written to: {router_dir}")
    print(f"Calib action distribution: {report['action_distribution']}")


if __name__ == "__main__":
    main()
