"""Evaluate selected-branch predictions; join current labels only at this stage."""
import argparse
from collections.abc import Mapping
from pathlib import Path
from _common import load_yaml_config, resolve_path
from agentic_cf_ctr.common.io_utils import read_parquet, read_json, write_json
from agentic_cf_ctr.common.metrics import compute_auc, compute_logloss
from agentic_cf_ctr.routing.actions import ACTIONS


def compute_call_costs(counts: Mapping[str, int]) -> dict[str, float]:
    """Count routed policy calls relative to uniform Full without a router."""
    if set(counts) - set(ACTIONS) or any(n < 0 for n in counts.values()):
        raise ValueError("Expected nonnegative counts for valid routed actions.")
    n_samples = sum(counts.values())
    if n_samples <= 0:
        raise ValueError("Expected at least one routed sample.")
    evidence_per_sample = sum(counts.get(a, 0) * c for a, c in zip(ACTIONS, [0, 2, 3])) / n_samples
    total_per_sample = evidence_per_sample + 1
    return {
        "router_calls_per_1k": 1000.0,
        "evidence_calls_per_1k": evidence_per_sample * 1000,
        "total_calls_per_1k": total_per_sample * 1000,
        "all_full_calls_per_1k": 3000.0,
        "normalized_total_cost_vs_all_full": total_per_sample / 3,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/smoke_test.yaml"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()
    cfg = load_yaml_config(args.config)
    paths = {k: resolve_path(v) for k, v in cfg["paths"].items()}
    pred = read_parquet(paths["prediction_dir"] / f"conditional_{args.split}_predictions.parquet")
    truth = read_parquet(paths["processed_dir"] / f"{args.split}_samples.parquet")[["sample_id", "label"]]
    if set(pred.sample_id) != set(truth.sample_id):
        raise ValueError("Predictions must cover the evaluation split exactly.")
    frame = pred.merge(truth, on="sample_id", validate="one_to_one")
    if frame.empty or not frame.route_action.isin(ACTIONS).all():
        raise ValueError("Expected a nonempty evaluation split with valid routed actions.")
    counts = frame.route_action.value_counts()
    mode = read_json(paths["report_dir"] / f"conditional_inference_{args.split}.json")
    report = {"split": args.split, "router_mode": mode["router_mode"], "evidence_backend": mode["backend"],
        "auc": float(compute_auc(frame.label, frame.final_score)),
        "logloss": float(compute_logloss(frame.label, frame.final_score)),
        "action_distribution": {a: {"count": int(counts.get(a, 0)), "ratio": float(counts.get(a, 0) / len(frame))} for a in ACTIONS},
        **compute_call_costs(counts.to_dict()),
        "note": "Analytical policy call counts; mock backend and fixed-action demo do not measure real LLM performance."}
    stem = "smoke_eval" if mode["router_mode"] == "fixed_action_demo" else "policy_eval"
    write_json(report, paths["report_dir"] / f"{stem}_{args.split}.json")
    print(report)


if __name__ == "__main__":
    main()
