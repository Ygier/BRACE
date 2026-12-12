"""Build train-only collaborative graph artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from _common import load_yaml_config, resolve_path
from agentic_cf_ctr.cf_graph.graph_builder import build_train_cf_graph, save_cf_graph
from agentic_cf_ctr.cf_graph.similarity import (
    compute_item_similarity,
    compute_item_tailness,
    compute_user_similarity,
)
from agentic_cf_ctr.common.io_utils import write_parquet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build train-only BRACE graph.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke_test.yaml"))
    return parser.parse_args()


def _nested_to_df(values: dict[Any, dict[Any, float]], left: str, right: str) -> pd.DataFrame:
    rows = [
        {left: left_id, right: right_id, "similarity": float(score)}
        for left_id, neighbors in values.items()
        for right_id, score in neighbors.items()
    ]
    return pd.DataFrame(rows, columns=[left, right, "similarity"])


def main() -> None:
    config = load_yaml_config(parse_args().config)
    paths = config["paths"]
    processed_dir = resolve_path(paths["processed_dir"])
    graph_dir = resolve_path(paths["graph_dir"])
    graph_dir.mkdir(parents=True, exist_ok=True)

    graph = build_train_cf_graph(processed_dir / "train_base_samples.parquet")
    top_k = int(config.get("graph", {}).get("similarity_top_k", 20))
    item_similarity = compute_item_similarity(graph, top_k=top_k)
    user_similarity = compute_user_similarity(graph, top_k=top_k)
    item_tailness = compute_item_tailness(graph["item_popularity"])

    save_cf_graph(graph, graph_dir / "train_base_cf_graph.pkl")
    write_parquet(_nested_to_df(item_similarity, "item_id", "similar_item_id"), graph_dir / "item_sim.parquet")
    write_parquet(_nested_to_df(user_similarity, "user_id", "similar_user_id"), graph_dir / "user_sim.parquet")
    write_parquet(
        pd.DataFrame(
            [
                {
                    "item_id": item_id,
                    "popularity": int(popularity),
                    "item_tailness": float(item_tailness.get(item_id, 0.0)),
                }
                for item_id, popularity in graph["item_popularity"].items()
            ]
        ),
        graph_dir / "item_popularity.parquet",
    )
    print(f"Train-only graph artifacts written to: {graph_dir}")


if __name__ == "__main__":
    main()
