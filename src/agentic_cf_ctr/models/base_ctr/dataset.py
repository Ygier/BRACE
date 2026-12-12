"""Dataset and collation utilities for the custom DeepFM backend."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from agentic_cf_ctr.common.io_utils import read_json, read_parquet


CTR_SAMPLE_COLUMNS = [
    "sample_id",
    "user_id",
    "candidate_item_id",
    "label",
    "timestamp",
    "user_history_item_ids",
    "user_history_labels",
    "user_history_timestamps",
    "gender",
    "age",
    "occupation",
    "candidate_title",
    "candidate_genres",
    "candidate_year",
]


def _to_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, float) and np.isnan(value):
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = ast.literal_eval(stripped)
            except (ValueError, SyntaxError):
                parsed = []
            return list(parsed) if isinstance(parsed, (list, tuple)) else []
        return [item for item in stripped.split("|") if item]
    return [value]


def _token(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value)


@dataclass
class CTRFeatureEncoder:
    """Index mappings for DeepFM sparse and multi-value features."""

    user_id: dict[str, int]
    candidate_item_id: dict[str, int]
    gender: dict[str, int]
    age: dict[str, int]
    occupation: dict[str, int]
    candidate_genres: dict[str, int]

    @classmethod
    def from_dataframe(
        cls,
        samples_df: pd.DataFrame,
        feature_vocab: dict[str, Any] | None = None,
    ) -> "CTRFeatureEncoder":
        feature_vocab = feature_vocab or {}

        def build_vocab(values: list[Any]) -> dict[str, int]:
            unique_values = sorted({_token(value) for value in values if _token(value)})
            return {value: index + 1 for index, value in enumerate(unique_values)}

        genre_values: list[str] = []
        for value in samples_df.get("candidate_genres", pd.Series(dtype=object)):
            genre_values.extend(str(genre) for genre in _to_list(value) if _token(genre))
        genre_values.extend(str(genre) for genre in feature_vocab.get("genre_vocab", []))

        return cls(
            user_id=build_vocab(samples_df["user_id"].tolist()),
            candidate_item_id=build_vocab(samples_df["candidate_item_id"].tolist()),
            gender=build_vocab(samples_df["gender"].tolist() + feature_vocab.get("gender_vocab", [])),
            age=build_vocab(samples_df["age"].tolist() + feature_vocab.get("age_vocab", [])),
            occupation=build_vocab(
                samples_df["occupation"].tolist() + feature_vocab.get("occupation_vocab", [])
            ),
            candidate_genres=build_vocab(genre_values),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CTRFeatureEncoder":
        return cls(
            user_id={str(key): int(value) for key, value in data["user_id"].items()},
            candidate_item_id={
                str(key): int(value) for key, value in data["candidate_item_id"].items()
            },
            gender={str(key): int(value) for key, value in data["gender"].items()},
            age={str(key): int(value) for key, value in data["age"].items()},
            occupation={str(key): int(value) for key, value in data["occupation"].items()},
            candidate_genres={
                str(key): int(value) for key, value in data["candidate_genres"].items()
            },
        )

    def to_dict(self) -> dict[str, dict[str, int]]:
        return {
            "user_id": self.user_id,
            "candidate_item_id": self.candidate_item_id,
            "gender": self.gender,
            "age": self.age,
            "occupation": self.occupation,
            "candidate_genres": self.candidate_genres,
        }

    def cardinalities(self) -> dict[str, int]:
        item_cardinality = max(self.candidate_item_id.values(), default=0) + 1
        return {
            "user_id": max(self.user_id.values(), default=0) + 1,
            "candidate_item_id": item_cardinality,
            "gender": max(self.gender.values(), default=0) + 1,
            "age": max(self.age.values(), default=0) + 1,
            "occupation": max(self.occupation.values(), default=0) + 1,
            "candidate_genres": max(self.candidate_genres.values(), default=0) + 1,
            "user_history_item_ids": item_cardinality,
        }

    def encode(self, feature_name: str, value: Any) -> int:
        mapping = getattr(self, feature_name)
        return mapping.get(_token(value), 0)

    def encode_genres(self, value: Any) -> list[int]:
        return [self.candidate_genres.get(_token(genre), 0) for genre in _to_list(value)]

    def encode_items(self, values: Any) -> list[int]:
        return [self.candidate_item_id.get(_token(item_id), 0) for item_id in _to_list(values)]


class BaseCTRDataset(Dataset):
    """PyTorch Dataset for processed CTR samples."""

    def __init__(
        self,
        samples_path: str | Path,
        feature_vocab: dict[str, Any] | str | Path | None = None,
        encoder: CTRFeatureEncoder | None = None,
        max_history_len: int = 50,
    ) -> None:
        self.samples_path = Path(samples_path)
        self.df = read_parquet(self.samples_path)
        missing_columns = set(CTR_SAMPLE_COLUMNS) - set(self.df.columns)
        if missing_columns:
            raise ValueError(f"CTR samples are missing required columns: {sorted(missing_columns)}")

        if isinstance(feature_vocab, (str, Path)):
            feature_vocab = read_json(feature_vocab)
        self.feature_vocab = feature_vocab or {}
        self.encoder = encoder or CTRFeatureEncoder.from_dataframe(self.df, self.feature_vocab)
        self.max_history_len = int(max_history_len)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.df.iloc[index]
        history_items = self.encoder.encode_items(row["user_history_item_ids"])[-self.max_history_len :]
        history_labels = [float(label) for label in _to_list(row["user_history_labels"])][-self.max_history_len :]
        genres = self.encoder.encode_genres(row["candidate_genres"])

        return {
            "sample_id": row["sample_id"],
            "raw_user_id": row["user_id"],
            "raw_candidate_item_id": row["candidate_item_id"],
            "label": float(row["label"]),
            "user_id": self.encoder.encode("user_id", row["user_id"]),
            "candidate_item_id": self.encoder.encode("candidate_item_id", row["candidate_item_id"]),
            "gender": self.encoder.encode("gender", row["gender"]),
            "age": self.encoder.encode("age", row["age"]),
            "occupation": self.encoder.encode("occupation", row["occupation"]),
            "candidate_genres": genres,
            "user_history_item_ids": history_items,
            "user_history_labels": history_labels,
        }


def _pad_int_sequences(sequences: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max((len(sequence) for sequence in sequences), default=0)
    max_len = max(max_len, 1)
    values = torch.zeros((len(sequences), max_len), dtype=torch.long)
    mask = torch.zeros((len(sequences), max_len), dtype=torch.float32)
    for row_index, sequence in enumerate(sequences):
        if not sequence:
            continue
        sequence_tensor = torch.tensor(sequence, dtype=torch.long)
        values[row_index, : len(sequence)] = sequence_tensor
        mask[row_index, : len(sequence)] = 1.0
    return values, mask


def _pad_float_sequences(sequences: list[list[float]], max_len: int) -> torch.Tensor:
    values = torch.zeros((len(sequences), max_len), dtype=torch.float32)
    for row_index, sequence in enumerate(sequences):
        if not sequence:
            continue
        values[row_index, : len(sequence)] = torch.tensor(sequence, dtype=torch.float32)
    return values


def base_ctr_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate variable-length genre and history fields for DeepFM."""
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.float32)
    collated: dict[str, Any] = {
        "sample_id": [item["sample_id"] for item in batch],
        "raw_user_id": [item["raw_user_id"] for item in batch],
        "raw_candidate_item_id": [item["raw_candidate_item_id"] for item in batch],
        "label": labels,
    }

    for feature_name in ["user_id", "candidate_item_id", "gender", "age", "occupation"]:
        collated[feature_name] = torch.tensor(
            [item[feature_name] for item in batch],
            dtype=torch.long,
        )

    genre_values, genre_mask = _pad_int_sequences([item["candidate_genres"] for item in batch])
    history_values, history_mask = _pad_int_sequences([item["user_history_item_ids"] for item in batch])
    history_labels = _pad_float_sequences(
        [item["user_history_labels"] for item in batch],
        history_values.shape[1],
    )

    collated["candidate_genres"] = genre_values
    collated["candidate_genres_mask"] = genre_mask
    collated["user_history_item_ids"] = history_values
    collated["user_history_mask"] = history_mask
    collated["user_history_labels"] = history_labels
    return collated
