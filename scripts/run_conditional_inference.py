"""Execute only the routed action, then calibrate it; target labels are excluded from inference inputs."""
import argparse
from pathlib import Path
from _common import load_yaml_config, resolve_path
from agentic_cf_ctr.common.io_utils import read_parquet, read_jsonl, write_parquet, write_json
from agentic_cf_ctr.agents.conditional_evidence import make_client, sample_context, calibrated_branch
from agentic_cf_ctr.models.calibrator.logistic_calibrator import LogisticCalibrator
from agentic_cf_ctr.routing.conditional import route_then_predict
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/smoke_test.yaml"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--backend", choices=["mock", "transformers"], default="transformers")
    args = parser.parse_args()
    cfg = load_yaml_config(args.config)
    paths = {k: resolve_path(v) for k, v in cfg["paths"].items()}
    split = args.split
    router = read_parquet(paths["prediction_dir"] / f"router_{split}_predictions.parquet")
    preaction = read_parquet(paths["router_dir"] / f"router_{split}_action_table.parquet").set_index("sample_id")
    if not router.sample_id.is_unique or set(router.sample_id) != set(preaction.index):
        raise ValueError("Expected exactly one router decision per impression.")
    action_by_id = router.set_index("sample_id").route_action
    samples = read_parquet(paths["processed_dir"] / f"{split}_samples.parquet").drop(columns=["label", "rating"], errors="ignore").set_index("sample_id")
    items = {str(r["item_id"]): r for r in read_parquet(paths["processed_dir"] / "items.parquet").to_dict("records")}
    path_records = {str(r["sample_id"]): r for r in read_jsonl(paths["path_dir"] / f"{split}_paths.jsonl")}
    client = None
    calibrators = {}
    counts = {"base_only": 0, "light_agent": 0, "full_agent": 0}
    rows = []
    for sid, impression in preaction.iterrows():
        row = {"sample_id": sid, **impression.to_dict()}
        row["base_score"] = float(row["score_base"])
        def branch(action, clean):
            nonlocal client
            if client is None:
                client = make_client(cfg, args.backend)
            feature_set = "base_short_long" if action == "light_agent" else "full"
            if action not in calibrators:
                calibrators[action] = LogisticCalibrator.load(paths["checkpoint_dir"] / f"logistic_calibrator_{feature_set}.pkl")
            context = sample_context({"sample_id": sid, **samples.loc[sid].to_dict()}, clean,
                                     path_records[str(sid)], clean, items)
            return calibrated_branch(clean, clean, context, action, client, calibrators[action])[0]
        result = route_then_predict(row, policy=lambda _: str(action_by_id.loc[sid]),
            light_branch=lambda clean: branch("light_agent", clean),
            full_branch=lambda clean: branch("full_agent", clean))
        counts[result["route_action"]] += 1
        rows.append(result)
    write_parquet(pd.DataFrame(rows), paths["prediction_dir"] / f"conditional_{split}_predictions.parquet")
    report = {"mode": "route_then_execute", "action_counts": counts,
              "evidence_calls": 2 * counts["light_agent"] + 3 * counts["full_agent"],
              "backend": args.backend, "router_mode": "fixed_action_demo" if "router_mode" in router else "trained_llm"}
    write_json(report, paths["report_dir"] / f"conditional_inference_{split}.json")
    print(report)


if __name__ == "__main__":
    main()
