"""Structured evidence schemas for agent outputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ShortTermEvidence:
    short_term_match: int
    support: str
    confidence: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LongTermEvidence:
    long_term_match: int
    preference_alignment: str
    risk: str
    confidence: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CollaborativePathEvidence:
    collaborative_support: int
    path_reliability: int
    path_conflict: int
    confidence: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
