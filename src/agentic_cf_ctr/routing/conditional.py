"""Route first, then run only the selected action (paper Eqs. 3 and 16).

Branch callbacks must return calibrated probabilities: light uses short/long
evidence, full additionally uses collaborative evidence. They are injected so
the same dispatcher works with local models or a separately hosted service.
The inference CLI connects this dispatcher to agent execution and calibration.
"""
from collections.abc import Callable, Mapping
import math
from typing import Any

from agentic_cf_ctr.routing.actions import validate_action


PREACTION_FIELDS = frozenset({
    "sample_id", "user_id", "candidate_item_id", "timestamp", "score_base",
    "base_score", "base_logit", "base_uncertainty", "base_hidden", "sample_type",
    "path_count", "support_path_count", "conflict_path_count", "path_conflict",
    "support_strength", "conflict_strength", "conflict_strength_ratio",
    "net_path_strength", "max_path_strength", "avg_path_strength", "user_sparsity", "item_tailness",
    "candidate_title", "candidate_genres", "candidate_year", "top_cf_paths_text",
    "user_history_item_ids", "user_history_labels", "user_history_timestamps",
}) | frozenset(f"base_hidden_{i}" for i in range(32))


def route_then_predict(
    impression: Mapping[str, Any],
    *,
    policy: Callable[[dict[str, Any]], str],
    light_branch: Callable[[dict[str, Any]], float],
    full_branch: Callable[[dict[str, Any]], float],
) -> dict[str, Any]:
    """Prevent outcome features reaching the policy; execute one branch only.

Past-history labels are allowed. The current target label, action utilities,
counterfactual scores, and generated evidence are excluded by the allowlist.
"""
    clean = {key: value for key, value in impression.items() if key in PREACTION_FIELDS}
    action = policy(dict(clean))
    validate_action(action)
    if action == "base_only":
        score = float(clean["base_score"] if "base_score" in clean else clean["score_base"])
    elif action == "light_agent":
        score = float(light_branch(dict(clean)))
    else:
        score = float(full_branch(dict(clean)))
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Selected branch must return a finite probability in [0, 1].")
    return {"sample_id": str(clean.get("sample_id", "")), "route_action": action, "final_score": score}
