"""Paper Eqs. 8–11: action-conditioned evidence, deterministic synthesis, calibration.

The Syn operator preserves structured fields, averages confidence,
and encodes evidence direction. Its tendency is an evidence feature, never a CTR
prediction. Only the fitted action calibrator estimates click probability.
"""
from typing import Any
import numpy as np
import pandas as pd

from agentic_cf_ctr.agents.agent_runner import _build_sample_context
from agentic_cf_ctr.agents.llm_client import MockLLMClient, build_llm_client
from agentic_cf_ctr.agents.output_parser import parse_short_term_output, parse_long_term_output, parse_collaborative_output
from agentic_cf_ctr.agents.prompt_builder import build_short_term_prompt, build_long_term_prompt, build_collaborative_path_prompt
from agentic_cf_ctr.models.calibrator.feature_builder import features_from_records, get_feature_columns
from agentic_cf_ctr.routing.actions import validate_action


def make_client(config: dict, backend: str):
    if backend == "mock":
        return MockLLMClient()
    if backend != "transformers":
        raise ValueError("Evidence backend must be mock or transformers.")
    agent = dict(config.get("agent", {}))
    if not agent.get("model_path") or "${" in agent["model_path"]:
        raise ValueError("Set LLM_MODEL_PATH to a licensed local model before inference.")
    return build_llm_client({**agent, "backend": "transformers", "do_sample": False, "temperature": 0.0})


def generate_evidence(context: dict[str, Any], action: str, client) -> dict:
    validate_action(action)
    if action == "base_only":
        return {"sample_id": str(context.get("sample_id", "")), "agent_used": 0}
    # The same preference prompts are used for light and full, allowing exact reuse.
    preference = dict(context)
    for key in ["item_paths", "user_paths", "multi_hop_paths", "path_features"]:
        preference.pop(key, None)
    short = parse_short_term_output(client.generate(build_short_term_prompt(preference)))
    long = parse_long_term_output(client.generate(build_long_term_prompt(preference)))
    collab = {}
    if action == "full_agent":
        collab = parse_collaborative_output(client.generate(build_collaborative_path_prompt(context)))
    components = [short, long] + ([collab] if collab else [])
    scores = [short["short_term_match"], long["long_term_match"]]
    if collab:
        scores.append(collab["collaborative_support"])
    tendency = float((np.mean(scores) - 1.0) / 4.0)
    return {
        "sample_id": str(context.get("sample_id", "")), "agent_used": 1,
        "short_term_match": short["short_term_match"], "long_term_match": long["long_term_match"],
        "collaborative_support": collab.get("collaborative_support", 0),
        "conflict_level": collab.get("path_conflict", 0),
        "confidence": float(np.mean([float(e.get("confidence", 0)) for e in components])),
        "agent_click_tendency": tendency,
        "decision": "increase_base_score" if tendency > .5 else "decrease_base_score" if tendency < .5 else "keep_base_score",
        "reason": " | ".join(str(e.get("reason", "")) for e in components),
    }


def sample_context(sample: dict, preaction: dict, path: dict, base: dict, items: dict) -> dict:
    # _build_sample_context explicitly constructs prompt fields and sanitizes target answers.
    return _build_sample_context(pd.Series(sample), pd.Series(preaction), path, pd.Series(base), items)


def calibrated_branch(base: dict, preaction: dict, context: dict, action: str, client, calibrator) -> tuple[float, dict]:
    evidence = generate_evidence(context, action, client)
    feature_set = "base_short_long" if action == "light_agent" else "full"
    features = features_from_records(base, preaction, evidence)
    score = float(calibrator.predict_proba(features[get_feature_columns(feature_set)])[0])
    return score, evidence
