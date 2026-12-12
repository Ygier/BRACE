from __future__ import annotations

import json

import pandas as pd
import pytest

from agentic_cf_ctr.routing.llm_router_parser import parse_router_output
from agentic_cf_ctr.routing.router_sft_data import (
    FORBIDDEN_PROMPT_FIELDS,
    RouterSftBuildConfig,
    _assert_prompt_is_clean,
    build_router_sft_records,
    build_router_user_prompt,
)


def _row(sample_id: str, action: str | None = None) -> dict:
    row = {
        "sample_id": sample_id,
        "score_base": 0.6,
        "base_uncertainty": 0.2,
        "path_count": 2,
        "support_path_count": 1,
        "conflict_path_count": 1,
        "path_conflict": 0.5,
        "support_strength": 0.4,
        "conflict_strength": 0.2,
        "conflict_strength_ratio": 0.33,
        "net_path_strength": 0.2,
        "user_sparsity": 0.1,
        "item_tailness": 0.3,
        "sample_type": "uncertain_with_paths",
        "best_utility_gap_over_base": 0.01,
    }
    if action is not None:
        row["route_action_label"] = action
    return row


def test_router_json_action_parser_is_strict_but_tolerant():
    assert parse_router_output('{"route_action":"full_agent"}')["route_action"] == "full_agent"
    assert parse_router_output("choose light_agent")["route_action"] == "light_agent"
    invalid = parse_router_output('{"route_action":"other"}')
    assert invalid["route_action"] == "base_only"
    assert invalid["parse_success"] is False


def test_router_sft_records_keep_val_test_without_assistant():
    train = pd.DataFrame([_row("s1", "base_only"), _row("s2", "light_agent")])
    val = pd.DataFrame([_row("v1")])
    train_records, input_records, report = build_router_sft_records(train, {"val": val})

    assert len(train_records) == 2
    assert train_records[0]["messages"][-1]["role"] == "assistant"
    assert input_records["val"][0]["messages"][-1]["role"] == "user"
    assert "route_action_label" not in input_records["val"][0]["messages"][-1]["content"]
    assert report["leakage_guard"]["validation_test_records_include_assistant"] is False


def test_router_margin_keeps_base_only_examples():
    table = pd.DataFrame(
        [
            {
                "sample_id": "base",
                "route_action_label": "base_only",
                "best_utility_gap_over_base": 0.0,
            },
            {
                "sample_id": "light",
                "route_action_label": "light_agent",
                "best_utility_gap_over_base": 0.002,
            },
        ]
    )

    records, _, report = build_router_sft_records(
        table,
        {},
        RouterSftBuildConfig(margin=0.001),
    )

    assert {record["sample_id"] for record in records} == {"base", "light"}
    assert report["train_action_distribution"] == {"base_only": 1, "light_agent": 1}


@pytest.mark.parametrize("title", [
    "Independent Record Label",
    "LABEL: Greatest Hits",
    'A song named "label": a retrospective',
    "The Oracle_action Sessions",
])
def test_router_accepts_natural_language_metadata_in_training_and_inference(title):
    row = {**_row("s1", "light_agent"), "candidate_title": title}
    train, inputs, _ = build_router_sft_records(
        pd.DataFrame([row]), {"test": pd.DataFrame([row])}
    )
    train_prompt = train[0]["messages"][1]["content"]
    assert train_prompt == inputs["test"][0]["messages"][1]["content"]
    assert json.dumps(title) in train_prompt


def test_router_prompt_excludes_outcome_fields_but_keeps_historical_feedback():
    safe = {
        **_row("s1"),
        "candidate_title": "Independent Record Label",
        "user_history_item_ids": ["past-item"],
        "user_history_labels": [1],
        "base_hidden_0": 0.123456,
    }
    with_outcomes = {**safe, **{key: "OUTCOME_SENTINEL" for key in FORBIDDEN_PROMPT_FIELDS},
                     "unknown_feature": "UNKNOWN_SENTINEL"}
    prompt = build_router_user_prompt(pd.Series(with_outcomes))
    assert prompt == build_router_user_prompt(pd.Series(safe))
    assert "OUTCOME_SENTINEL" not in prompt
    assert "UNKNOWN_SENTINEL" not in prompt
    assert '"item": "past-item", "feedback": "liked"' in prompt
    assert "base_hidden=[0.123456," in prompt


@pytest.mark.parametrize("key", ["label", "LABEL", "route_action_label", "score_full"])
def test_router_guard_rejects_exact_training_field_names(key):
    with pytest.raises(ValueError, match="forbidden training-only fields"):
        _assert_prompt_is_clean({key: 1})


def test_router_guard_accepts_allowed_keys_with_training_terms_in_values():
    _assert_prompt_is_clean({"candidate_title": "Independent Record Label", "user_history_labels": [1]})
