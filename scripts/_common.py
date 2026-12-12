"""Small script helpers for the BRACE implementation."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    return _expand(config)


def _expand(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, str):
        return os.path.expandvars(value)
    return value


def resolve_path(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else PROJECT_ROOT / item


def split_names(config: dict[str, Any]) -> list[str]:
    return list(config.get("splits", ["calib_train", "val", "test"]))
