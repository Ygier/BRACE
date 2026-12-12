"""Prepare binary-feedback CTR samples and train/calib/val/test splits."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from _common import load_yaml_config, resolve_path
from agentic_cf_ctr.common.io_utils import write_json, write_parquet
from agentic_cf_ctr.datasets.ml100k.feature_builder import build_feature_vocab
from agentic_cf_ctr.datasets.ml100k.preprocess import preprocess_interactions
from agentic_cf_ctr.datasets.ml100k.sample_builder import build_samples
from agentic_cf_ctr.datasets.ml100k.splitter import (
    build_scheme_b_userwise_split_report,
    temporal_split,
    temporal_split_train_userwise,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare BRACE CTR splits.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke_test.yaml"))
    return parser.parse_args()


def _load_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(resolve_path(path))


def main() -> None:
    config = load_yaml_config(parse_args().config)
    dataset = config["dataset"]
    output_dir = resolve_path(config["paths"]["processed_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    users = _load_csv(dataset["users_csv"])
    items = _load_csv(dataset["items_csv"])
    ratings = _load_csv(dataset["interactions_csv"])
    interactions = preprocess_interactions(ratings)
    samples = build_samples(interactions, users, items)

    train, val, test = temporal_split(
        samples,
        train_ratio=float(dataset.get("train_ratio", 0.6)),
        val_ratio=float(dataset.get("val_ratio", 0.2)),
        test_ratio=float(dataset.get("test_ratio", 0.2)),
    )
    train_base, calib_train = temporal_split_train_userwise(
        train,
        calib_ratio=float(dataset.get("calib_ratio", 0.35)),
        min_user_train_samples=int(dataset.get("min_user_train_samples", 2)),
    )
    splits = {
        "train_base": train_base,
        "calib_train": calib_train,
        "val": val,
        "test": test,
    }
    feature_vocab = build_feature_vocab(users, items, interactions)
    report = build_scheme_b_userwise_split_report(
        splits,
        calib_ratio=float(dataset.get("calib_ratio", 0.35)),
        min_user_train_samples=int(dataset.get("min_user_train_samples", 2)),
    )

    write_parquet(users, output_dir / "users.parquet")
    write_parquet(items, output_dir / "items.parquet")
    write_parquet(interactions, output_dir / "interactions.parquet")
    for split, frame in splits.items():
        write_parquet(frame, output_dir / f"{split}_samples.parquet")
    write_json(feature_vocab, output_dir / "feature_vocab.json")
    write_json(report, output_dir / "split_report.json")

    print("Prepared CTR splits:")
    for split, frame in splits.items():
        print(f"  {split}: rows={len(frame)}, positive_rate={frame['label'].mean():.3f}")
    print(f"Processed data directory: {output_dir}")


if __name__ == "__main__":
    main()
