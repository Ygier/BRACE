"""Train-only collaborative-filtering graph construction."""

from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from agentic_cf_ctr.common.io_utils import ensure_dir, read_parquet


REQUIRED_TRAIN_SAMPLE_COLUMNS = {"user_id", "candidate_item_id", "label"}


def build_train_cf_graph(train_samples: pd.DataFrame | str | Path) -> dict[str, Any]:
    """Build the CF graph using only train samples."""
    if isinstance(train_samples, (str, Path)):
        train_df = read_parquet(train_samples)
    else:
        train_df = train_samples.copy()

    missing_columns = REQUIRED_TRAIN_SAMPLE_COLUMNS - set(train_df.columns)
    if missing_columns:
        raise ValueError(f"train_samples is missing required columns: {sorted(missing_columns)}")

    user_positive_items: dict[Any, set[Any]] = defaultdict(set)
    user_negative_items: dict[Any, set[Any]] = defaultdict(set)
    item_positive_users: dict[Any, set[Any]] = defaultdict(set)
    item_negative_users: dict[Any, set[Any]] = defaultdict(set)
    user_item_label: dict[tuple[Any, Any], int] = {}
    item_popularity: dict[Any, int] = defaultdict(int)
    user_history_len: dict[Any, int] = defaultdict(int)

    for row in train_df.itertuples(index=False):
        user_id = getattr(row, "user_id")
        item_id = getattr(row, "candidate_item_id")
        label = int(getattr(row, "label"))

        user_item_label[(user_id, item_id)] = label
        item_popularity[item_id] += 1
        user_history_len[user_id] += 1

        if label == 1:
            user_positive_items[user_id].add(item_id)
            item_positive_users[item_id].add(user_id)
        elif label == 0:
            user_negative_items[user_id].add(item_id)
            item_negative_users[item_id].add(user_id)
        else:
            raise ValueError(f"Unexpected label in train_samples: {label}")

    return {
        "user_positive_items": dict(user_positive_items),
        "user_negative_items": dict(user_negative_items),
        "item_positive_users": dict(item_positive_users),
        "item_negative_users": dict(item_negative_users),
        "user_item_label": user_item_label,
        "item_popularity": dict(item_popularity),
        "user_history_len": dict(user_history_len),
    }


def save_cf_graph(graph: dict[str, Any], path: str | Path) -> None:
    graph_path = Path(path)
    ensure_dir(graph_path.parent)
    with graph_path.open("wb") as file:
        pickle.dump(graph, file)


def load_cf_graph(path: str | Path) -> dict[str, Any]:
    graph_path = Path(path)
    if not graph_path.exists():
        raise FileNotFoundError(f"CF graph file not found: {graph_path}")
    with graph_path.open("rb") as file:
        return pickle.load(file)
