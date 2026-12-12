import pytest
from agentic_cf_ctr.agents.conditional_evidence import generate_evidence
from agentic_cf_ctr.agents.llm_client import MockLLMClient
from agentic_cf_ctr.models.calibrator.feature_builder import features_from_records, get_feature_columns


@pytest.mark.parametrize("action,n_calls", [("base_only",0),("light_agent",2),("full_agent",3)])
def test_action_evidence_contract(action, n_calls):
    client = MockLLMClient()
    context = {"sample_id":"s", "item_paths":[{"description":"PATH_SENTINEL"}],
               "path_features":{"path_conflict":.5}}
    evidence = generate_evidence(context, action, client)
    assert len(client.calls) == n_calls
    assert all("PATH_SENTINEL" not in p for p in client.calls[:2])
    if action == "full_agent":
        assert "PATH_SENTINEL" in client.calls[2]
    assert "final_score" not in evidence and "ctr" not in evidence


def test_calibration_features_are_target_free_and_include_backbone_representation():
    base = {"base_score":.5,"base_logit":0,"base_hidden_0":.2,"label":1}
    evidence = generate_evidence({"sample_id":"s"}, "full_agent", MockLLMClient())
    first = features_from_records(base, {"path_conflict":.2}, evidence)
    second = features_from_records({**base,"label":0}, {"path_conflict":.2}, evidence)
    cols = get_feature_columns("full")
    assert "label" not in cols and "base_hidden_0" in cols
    assert first[cols].equals(second[cols])


def test_preferences_are_identical_across_light_and_full():
    context = {"sample_id":"s", "item_paths":[{"description":"path"}]}
    light, full = MockLLMClient(), MockLLMClient()
    generate_evidence(context, "light_agent", light)
    generate_evidence(context, "full_agent", full)
    assert light.calls == full.calls[:2]


def test_sft_truncation_preserves_action_and_masks_prompt(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_router import RouterFineTuningDataset, RouterFineTuningExample
    class Tokenizer:
        chat_template = None
        eos_token = "\x03"
        def __call__(self, text, **kwargs):
            return {"input_ids": [ord(c) for c in text]}
    target = '{"route_action":"full_agent"}'
    example = RouterFineTuningExample("s", [
        {"role":"system","content":"routing"},
        {"role":"user","content":"long prompt " * 100},
        {"role":"assistant","content":target}], {})
    item = RouterFineTuningDataset([example], Tokenizer(), 80)[0]
    assert len(item["input_ids"]) == 80
    supervised = "".join(chr(t) for t in item["labels"] if t != -100)
    assert supervised == target + "\n\x03"


def test_calibration_uses_executed_action_evidence(monkeypatch):
    import pandas as pd
    from agentic_cf_ctr.models.calibrator import feature_builder as f
    base = {"sample_id":"s", "base_score":.5,"base_logit":0,"label":1}
    prior = {"sample_id":"s", "agent_used":0, "path_conflict":.2}
    evidence = generate_evidence({"sample_id":"s"}, "full_agent", MockLLMClient())
    monkeypatch.setattr(f,"_read_inputs",lambda split,cfg: tuple(pd.DataFrame([v]) for v in [base,prior,evidence]))
    training = f.build_fusion_features("calib_train",{},"full")
    deployment = f.features_from_records(base,prior,evidence)
    cols = f.get_feature_columns("full")
    assert training.agent_used.iloc[0] == 1
    assert training[cols].equals(deployment[cols])


def test_heldout_preaction_table_preserves_path_statistics_without_outcomes(monkeypatch):
    import pandas as pd
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_router_labels import _router_table_for_eval
    base = pd.DataFrame([{"sample_id":"s", "score_base":.5, "base_logit":0}])
    routed = pd.DataFrame([{"sample_id":"s", "path_count":2, "max_path_strength":.8,
                            "avg_path_strength":.4, "sample_type":"prior", "label":1,
                            "score_full":.9, "short_term_match":5}])
    table = _router_table_for_eval(base,routed)
    assert table.columns.is_unique
    assert table.max_path_strength.iloc[0] == .8 and table.avg_path_strength.iloc[0] == .4
    assert table.sample_type.iloc[0] == "prior"
    assert not {"label","score_full","short_term_match"}.intersection(table.columns)
