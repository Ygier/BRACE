"""Build deployable pre-action features for routing and diagnostics.

Sample-group indicators summarize pre-action uncertainty and path statistics.
Calibration uses the evidence produced by each evaluated action; inference uses
the action selected by the trained router.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import load_yaml_config, resolve_path, split_names
from agentic_cf_ctr.common.io_utils import read_jsonl, read_parquet, write_parquet
from agentic_cf_ctr.routing.route_features import build_route_features, load_path_features
from agentic_cf_ctr.routing.rule_router import route_dataframe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build BRACE pre-action router features.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke_test.yaml"))
    parser.add_argument("--split", choices=["calib_train", "val", "test", "all"], default="all")
    return parser.parse_args()


def _router_config(config: dict) -> dict:
    router = dict(config.get("router", {}))
    router.setdefault("uncertainty_threshold", 0.7)
    router.setdefault("min_path_count", 1)
    router.setdefault("certain_conflict_mode", "strict_strength")
    return router


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    paths = config["paths"]
    processed_dir = resolve_path(paths["processed_dir"])
    prediction_dir = resolve_path(paths["prediction_dir"])
    graph_dir = resolve_path(paths["graph_dir"])
    path_dir = resolve_path(paths["path_dir"])
    selected_splits = split_names(config) if args.split == "all" else [args.split]

    item_popularity = read_parquet(graph_dir / "item_popularity.parquet")
    for split in selected_splits:
        base = read_parquet(prediction_dir / f"base_{split}_predictions.parquet")
        samples = read_parquet(processed_dir / f"{split}_samples.parquet")
        path_features = load_path_features(path_dir / f"{split}_paths.jsonl")
        route_features = build_route_features(
            base_pred_df=base,
            sample_df=samples,
            path_feature_df=path_features,
            item_popularity_df=item_popularity,
        )
        routed = route_dataframe(route_features, _router_config(config))
        hidden_columns = [c for c in base if c.startswith("base_hidden_")]
        routed = routed.merge(base[["sample_id"] + hidden_columns], on="sample_id", validate="one_to_one")
        # Preserve only deployable metadata; never copy the current target label.
        columns = [c for c in ["sample_id", "candidate_title", "candidate_genres",
                   "candidate_year", "user_history_item_ids", "user_history_labels",
                   "user_history_timestamps"] if c in samples]
        routed = routed.merge(samples[columns], on="sample_id", validate="one_to_one")
        summaries = {str(r["sample_id"]): " | ".join(
            str(p.get("description", "")) for p in r.get("paths", [])[:5])
            for r in read_jsonl(path_dir / f"{split}_paths.jsonl")}
        routed["top_cf_paths_text"] = routed["sample_id"].astype(str).map(summaries).fillna("")
        write_parquet(routed, prediction_dir / f"{split}_routed_samples.parquet")
        print(f"{split}: wrote {len(routed)} routed rows")


if __name__ == "__main__":
    main()
