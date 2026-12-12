"""Base CTR backend interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


class BaseCTRBackend(ABC):
    """Abstract interface for swappable Base CTR implementations."""

    @abstractmethod
    def train(self, config: dict[str, Any]) -> dict[str, Any]:
        """Train a Base CTR model and return training metadata."""

    @abstractmethod
    def predict(self, config: dict[str, Any], split: str) -> pd.DataFrame:
        """Generate Base CTR predictions for a split."""
