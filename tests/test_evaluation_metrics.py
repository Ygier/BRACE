import numpy as np
import pytest
from pathlib import Path

from agentic_cf_ctr.common.metrics import compute_auc, compute_logloss


def test_metrics_are_finite_for_binary_smoke_predictions():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.6, 0.9])

    assert compute_auc(labels, scores) == 1.0
    assert 0.0 < compute_logloss(labels, scores) < 1.0


@pytest.fixture
def call_costs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from evaluate import compute_call_costs
    return compute_call_costs


@pytest.mark.parametrize("action,evidence_per_1k,normalized", [
    ("base_only", 0, 1 / 3),
    ("light_agent", 2000, 1),
    ("full_agent", 3000, 4 / 3),
])
def test_routed_costs_use_uniform_full_without_router_as_baseline(call_costs, action, evidence_per_1k, normalized):
    report = call_costs({action: 1000})
    assert report["router_calls_per_1k"] == 1000
    assert report["evidence_calls_per_1k"] == evidence_per_1k
    assert report["total_calls_per_1k"] == evidence_per_1k + 1000
    assert report["all_full_calls_per_1k"] == 3000
    assert report["normalized_total_cost_vs_all_full"] == pytest.approx(normalized)


@pytest.mark.parametrize("evidence_per_1k,expected_cost", [(1924, 0.975), (759, 0.586), (1782, 0.927)])
def test_call_budget_normalization(call_costs, evidence_per_1k, expected_cost):
    # Synthetic mixtures realize the requested per-1K evidence budgets exactly.
    report = call_costs({"base_only": 3000 - evidence_per_1k, "full_agent": evidence_per_1k})
    assert report["evidence_calls_per_1k"] == pytest.approx(evidence_per_1k)
    assert round(report["normalized_total_cost_vs_all_full"], 3) == expected_cost


@pytest.mark.parametrize("counts", [{}, {"base_only": 0}, {"full_agent": -1}, {"other": 1}])
def test_call_costs_reject_invalid_counts(call_costs, counts):
    with pytest.raises(ValueError):
        call_costs(counts)
