"""Build SFT records for the BRACE LLM Router."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd
from agentic_cf_ctr.routing.route_features import _to_list

from agentic_cf_ctr.routing.actions import ACTIONS
from agentic_cf_ctr.routing.conditional import PREACTION_FIELDS


SYSTEM_PROMPT = (
    "You are the BRACE benefit-aware routing policy for CTR prediction. "
    "Select exactly one action from base_only, light_agent, and full_agent "
    "according to the expected prediction benefit for the current impression. "
    "Return valid JSON only."
)

FORBIDDEN_PROMPT_FIELDS = {
    "label",
    "score_light",
    "score_full",
    "loss_base",
    "loss_light",
    "loss_full",
    "utility_base",
    "utility_light",
    "utility_full",
    "route_action_label",
    "oracle_action",
}


@dataclass(frozen=True)
class RouterSftBuildConfig:
    margin: float = 0.0
    assistant_format: str = "minimal_json"
    balance_strategy: str = "none"
    oversample_base: float = 1.0
    oversample_light: float = 1.0
    oversample_full: float = 1.0
    seed: int = 2026


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(round(_safe_float(value, float(default))))
    except (TypeError, ValueError):
        return default


def _format_numeric(row: pd.Series) -> str:
    fields = [
        ("base_score", "score_base", "{:.6f}"),
        ("base_uncertainty", "base_uncertainty", "{:.6f}"),
        ("path_count", "path_count", "{:.0f}"),
        ("support_path_count", "support_path_count", "{:.0f}"),
        ("conflict_path_count", "conflict_path_count", "{:.0f}"),
        ("path_conflict", "path_conflict", "{:.6f}"),
        ("support_strength", "support_strength", "{:.6f}"),
        ("conflict_strength", "conflict_strength", "{:.6f}"),
        ("conflict_strength_ratio", "conflict_strength_ratio", "{:.6f}"),
        ("net_path_strength", "net_path_strength", "{:.6f}"),
        ("user_sparsity", "user_sparsity", "{:.6f}"),
        ("item_tailness", "item_tailness", "{:.6f}"),
    ]
    values = []
    for display_name, column, fmt in fields:
        values.append(f"{display_name}={fmt.format(_safe_float(row.get(column), 0.0))}")
    hidden = [_safe_float(row.get(f"base_hidden_{i}")) for i in range(32)]
    values.append("base_hidden=" + json.dumps([round(v, 6) for v in hidden]))
    return "; ".join(values)


def _assert_prompt_is_clean(fields: Mapping[str, Any]) -> None:
    """Check structured input keys; metadata values are natural-language content."""
    leaked = sorted({str(key).lower() for key in fields} & FORBIDDEN_PROMPT_FIELDS)
    if leaked:
        raise ValueError(f"Router input contains forbidden training-only fields: {leaked}")


def build_router_user_prompt(row: pd.Series) -> str:
    """Build a deployable router prompt from pre-action features only."""
    features = {key: value for key, value in row.items() if key in PREACTION_FIELDS}
    _assert_prompt_is_clean(features)
    row = pd.Series(features, dtype=object)
    lines = [
        "Select the action expected to provide the greatest CTR prediction benefit for this impression.",
        "",
        "Actions:",
        "- base_only: use the base CTR prediction without agent evidence.",
        "- light_agent: use short-term and long-term preference evidence.",
        "- full_agent: additionally use collaborative-path evidence.",
        "",
        "Benefit-oriented decision guidance:",
        "- Select base_only when pre-action features indicate that extra evidence is unlikely to improve prediction.",
        "- Select light_agent when user preference evidence is expected to correct or refine the base score.",
        "- Select full_agent when uncertainty and train-only collaborative-path statistics indicate additional relational evidence may improve prediction.",
        "",
        "Deployable input features:",
        f"sample_type_prior={str(row.get('sample_type', ''))}",
        _format_numeric(row),
    ]
    top_paths = str(row.get("top_cf_paths_text", "") or "").strip()
    lines.append(f"top_cf_paths={top_paths}" if top_paths else "top_cf_paths=none")
    candidate = {key: str(row[key]) for key in ["candidate_title", "candidate_genres", "candidate_year"] if key in row}
    history_items = _to_list(row.get("user_history_item_ids"))[-50:]
    history_feedback = _to_list(row.get("user_history_labels"))[-50:]
    history = [{"item": str(item), "feedback": "liked" if int(feedback) == 1 else "disliked"}
               for item, feedback in zip(history_items, history_feedback)]
    if candidate:
        lines.append("candidate=" + json.dumps(candidate, ensure_ascii=False))
    if history:
        lines.append("past_behavior=" + json.dumps(history, ensure_ascii=False))
    lines.append("")
    lines.append('Return exactly: {"route_action":"base_only|light_agent|full_agent"}')
    return "\n".join(lines)


def _assistant_message(action: str, assistant_format: str) -> str:
    if action not in ACTIONS:
        raise ValueError(f"Invalid route action label for SFT: {action}")
    if assistant_format == "minimal_json":
        return json.dumps({"route_action": action}, separators=(",", ":"), ensure_ascii=False)
    if assistant_format == "full_json":
        return json.dumps(
            {
                "route_action": action,
                "reason": "Selected by out-of-fold action utility on calib_train.",
            },
            ensure_ascii=False,
        )
    raise ValueError(f"Unsupported assistant_format: {assistant_format}")


def build_router_record(
    row: pd.Series,
    *,
    split: str,
    include_assistant: bool,
    assistant_format: str = "minimal_json",
) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_router_user_prompt(row)},
    ]
    if include_assistant:
        messages.append(
            {
                "role": "assistant",
                "content": _assistant_message(str(row["route_action_label"]), assistant_format),
            }
        )
    return {
        "sample_id": str(row["sample_id"]),
        "messages": messages,
        "metadata": {
            "split": split,
            "sample_type": str(row.get("sample_type", "")),
            "contains_assistant": bool(include_assistant),
        },
    }


def _oversample(df: pd.DataFrame, cfg: RouterSftBuildConfig) -> pd.DataFrame:
    if cfg.balance_strategy == "none":
        return df.copy()
    if cfg.balance_strategy != "action_oversample":
        raise ValueError(f"Unsupported balance_strategy: {cfg.balance_strategy}")
    multipliers = {
        "base_only": cfg.oversample_base,
        "light_agent": cfg.oversample_light,
        "full_agent": cfg.oversample_full,
    }
    rng = random.Random(cfg.seed)
    parts = []
    for action in ACTIONS:
        subset = df[df["route_action_label"] == action].copy()
        multiplier = max(float(multipliers[action]), 0.0)
        repeats = int(math.floor(multiplier))
        fraction = multiplier - repeats
        for _ in range(repeats):
            parts.append(subset.copy())
        if fraction > 0 and not subset.empty:
            sample_size = int(round(len(subset) * fraction))
            if sample_size:
                parts.append(subset.sample(n=sample_size, replace=True, random_state=cfg.seed + len(parts)))
    if not parts:
        return df.iloc[:0].copy()
    output = pd.concat(parts, ignore_index=True)
    order = list(range(len(output)))
    rng.shuffle(order)
    return output.iloc[order].reset_index(drop=True)


def build_router_sft_records(
    train_table: pd.DataFrame,
    input_tables: dict[str, pd.DataFrame],
    config: RouterSftBuildConfig | dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Create train SFT records and val/test inference records.

    ``train_table`` must come from calib_train OOF action utilities. Input
    tables for validation/test must not contain labels, losses, or oracle action
    labels; this function writes no assistant messages for them.
    """
    cfg = config if isinstance(config, RouterSftBuildConfig) else RouterSftBuildConfig(**(config or {}))
    if "route_action_label" not in train_table.columns:
        raise ValueError("train_table must contain route_action_label from calib_train OOF utilities.")
    eligible = train_table.copy()
    if "best_utility_gap_over_base" in eligible.columns:
        utility_gap = pd.to_numeric(
            eligible["best_utility_gap_over_base"],
            errors="coerce",
        ).fillna(0.0)
        keep_mask = eligible["route_action_label"].eq("base_only") | utility_gap.ge(cfg.margin)
        eligible = eligible[keep_mask]
    eligible = _oversample(eligible, cfg)
    train_records = [
        build_router_record(row, split="calib_train", include_assistant=True, assistant_format=cfg.assistant_format)
        for _, row in eligible.iterrows()
    ]
    input_records = {
        split: [
            build_router_record(row, split=split, include_assistant=False, assistant_format=cfg.assistant_format)
            for _, row in table.iterrows()
        ]
        for split, table in input_tables.items()
    }
    report = {
        "num_train_records": len(train_records),
        "train_action_distribution": eligible["route_action_label"].value_counts().to_dict(),
        "input_records": {split: len(records) for split, records in input_records.items()},
        "leakage_guard": {
            "train_records_use_calib_train_only": True,
            "validation_test_records_include_assistant": False,
            "allowed_input_fields": sorted(PREACTION_FIELDS),
            "forbidden_prompt_fields": sorted(FORBIDDEN_PROMPT_FIELDS),
        },
    }
    return train_records, input_records, report
