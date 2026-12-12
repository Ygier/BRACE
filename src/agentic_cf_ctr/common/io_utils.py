"""Common filesystem and serialization helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not already exist and return it as a Path."""
    directory = Path(path)
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(f"Failed to create directory: {directory}") from exc
    return directory


def _ensure_parent(path: Path) -> None:
    if path.parent:
        ensure_dir(path.parent)


def read_parquet(path: str | Path) -> pd.DataFrame:
    """Read a parquet file into a DataFrame."""
    parquet_path = Path(path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")
    try:
        return pd.read_parquet(parquet_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to read parquet file: {parquet_path}. Reason: {exc}") from exc


def write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    """Write a DataFrame to parquet, creating parent directories first."""
    parquet_path = Path(path)
    _ensure_parent(parquet_path)
    try:
        df.to_parquet(parquet_path, index=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to write parquet file: {parquet_path}. Reason: {exc}") from exc


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file where each non-empty line is a JSON object."""
    jsonl_path = Path(path)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")

    records: list[dict[str, Any]] = []
    try:
        with jsonl_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                record = json.loads(stripped)
                if not isinstance(record, dict):
                    raise ValueError("JSONL records must be JSON objects.")
                records.append(record)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON on line {line_number} in {jsonl_path}") from exc
    except OSError as exc:
        raise OSError(f"Failed to read JSONL file: {jsonl_path}") from exc
    return records


def write_jsonl(records: list[dict[str, Any]], path: str | Path) -> None:
    """Write records as UTF-8 JSONL, one JSON object per line."""
    jsonl_path = Path(path)
    _ensure_parent(jsonl_path)
    try:
        with jsonl_path.open("w", encoding="utf-8") as file:
            for index, record in enumerate(records):
                if not isinstance(record, dict):
                    raise TypeError(f"JSONL record at index {index} is not a dict.")
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        raise OSError(f"Failed to write JSONL file: {jsonl_path}") from exc


def read_json(path: str | Path) -> dict[str, Any]:
    """Read a UTF-8 JSON object file."""
    json_path = Path(path)
    if not json_path.exists():
        raise FileNotFoundError(f"JSON file not found: {json_path}")
    try:
        with json_path.open("r", encoding="utf-8") as file:
            obj = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON file: {json_path}") from exc
    except OSError as exc:
        raise OSError(f"Failed to read JSON file: {json_path}") from exc

    if not isinstance(obj, dict):
        raise ValueError(f"JSON file must contain an object: {json_path}")
    return obj


def write_json(obj: dict[str, Any], path: str | Path) -> None:
    """Write a UTF-8 JSON object file."""
    if not isinstance(obj, dict):
        raise TypeError("write_json expects a dict object.")

    json_path = Path(path)
    _ensure_parent(json_path)
    try:
        with json_path.open("w", encoding="utf-8") as file:
            json.dump(obj, file, ensure_ascii=False, indent=2)
            file.write("\n")
    except OSError as exc:
        raise OSError(f"Failed to write JSON file: {json_path}") from exc
