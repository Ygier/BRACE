import pytest
from agentic_cf_ctr.routing.conditional import route_then_predict


@pytest.mark.parametrize("action,expected_calls,expected_score", [
    ("base_only", [], .4), ("light_agent", ["light"], .6), ("full_agent", ["full"], .7),
])
def test_only_selected_branch_runs_and_policy_cannot_see_outcomes(action, expected_calls, expected_score):
    calls = []
    impression = {"sample_id": "x", "base_score": .4, "user_history_labels": [1, 0],
                  "label": 1, "score_light": .9, "route_action_label": "full_agent", "short_term_match": 5}
    def policy(features):
        assert features == {"sample_id": "x", "base_score": .4, "user_history_labels": [1, 0]}
        return action
    def light(features):
        calls.append("light")
        return .6
    def full(features):
        calls.append("full")
        return .7
    result = route_then_predict(impression, policy=policy, light_branch=light, full_branch=full)
    assert calls == expected_calls
    assert result["final_score"] == expected_score
