"""Sample type labels used by the rule-based router."""

from __future__ import annotations

from enum import Enum


class SampleType(str, Enum):
    EASY_PATH_POOR = "EASY_PATH_POOR"
    UNCERTAIN_PATH_RICH = "UNCERTAIN_PATH_RICH"
    UNCERTAIN_PATH_POOR = "UNCERTAIN_PATH_POOR"
    CERTAIN_BUT_CONFLICT = "CERTAIN_BUT_CONFLICT"
