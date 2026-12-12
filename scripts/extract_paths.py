"""Extract support/conflict collaborative paths for routed splits."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from _common import load_yaml_config, resolve_path, split_names
from agentic_cf_ctr.cf_graph.graph_builder import load_cf_graph
from agentic_cf_ctr.cf_graph.path_extractor import extract_paths_for_samples
from agentic_cf_ctr.common.io_utils import read_parquet, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract BRACE collaborative paths.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke_test.yaml"))
    parser.add_argument("--split", choices=["calib_train", "val", "test", "all"], default="all")
    return parser.parse_args()


def _similarity_to_nested(df: pd.DataFrame, left: str, right: str) -> dict[Any, dict[Any, float]]:
    output: dict[Any, dict[Any, float]] = {}
    for row in df.itertuples(index=False):
        output.setdefault(getattr(row, left), {})[getattr(row, right)] = float(row.similarity)
    return output


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    paths = config["paths"]
    processed_dir = resolve_path(paths["processed_dir"])
    graph_dir = resolve_path(paths["graph_dir"])
    path_dir = resolve_path(paths["path_dir"])
    path_dir.mkdir(parents=True, exist_ok=True)
    path_cfg = config.get("paths_config", {})

    graph = load_cf_graph(graph_dir / "train_base_cf_graph.pkl")
    item_similarity = _similarity_to_nested(read_parquet(graph_dir / "item_sim.parquet"), "item_id", "similar_item_id")
    user_similarity = _similarity_to_nested(read_parquet(graph_dir / "user_sim.parquet"), "user_id", "similar_user_id")
    selected_splits = split_names(config) if args.split == "all" else [args.split]
    for split in selected_splits:
        samples = read_parquet(processed_dir / f"{split}_samples.parquet")
        records = extract_paths_for_samples(
            samples,
            graph=graph,
            item_similarity=item_similarity,
            user_similarity=user_similarity,
            top_m_support=int(path_cfg.get("top_m_support", 3)),
            top_k_conflict=int(path_cfg.get("top_k_conflict", 3)),
            show_progress=False,
        )
        write_jsonl(records, path_dir / f"{split}_paths.jsonl")
        print(f"{split}: wrote {len(records)} path records")


if __name__ == "__main__":
    main()
