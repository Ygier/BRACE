"""Materialize counterfactual evidence on calib_train only (paper Eqs. 8–14)."""
import argparse
from pathlib import Path
from _common import load_yaml_config, resolve_path
from agentic_cf_ctr.agents.conditional_evidence import make_client, sample_context, generate_evidence
from agentic_cf_ctr.common.io_utils import read_parquet, read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/smoke_test.yaml"))
    parser.add_argument("--split", choices=["calib_train"], default="calib_train")
    parser.add_argument("--backend", choices=["mock", "transformers"], default="transformers")
    args = parser.parse_args()
    cfg = load_yaml_config(args.config)
    paths = {k: resolve_path(v) for k, v in cfg["paths"].items()}
    samples = read_parquet(paths["processed_dir"] / "calib_train_samples.parquet").set_index("sample_id")
    base = read_parquet(paths["prediction_dir"] / "base_calib_train_predictions.parquet").set_index("sample_id")
    routed = read_parquet(paths["prediction_dir"] / "calib_train_routed_samples.parquet").set_index("sample_id")
    items = {str(row["item_id"]): row for row in read_parquet(paths["processed_dir"] / "items.parquet").to_dict("records")}
    path_records = {str(r["sample_id"]): r for r in read_jsonl(paths["path_dir"] / "calib_train_paths.jsonl")}
    client = make_client(cfg, args.backend)
    records = {a: [] for a in ["light_agent", "full_agent"]}
    for sid, row in samples.iterrows():
        context = sample_context({"sample_id": sid, **row.to_dict()}, routed.loc[sid].to_dict(),
                                 path_records[str(sid)], base.loc[sid].to_dict(), items)
        for action in records:
            records[action].append(generate_evidence(context, action, client))
    for action, rows in records.items():
        write_jsonl(rows, paths["agent_output_dir"] / f"calib_train_{action}_evidence.jsonl")
        print(f"calib_train: {len(rows)} {action} evidence records")


if __name__ == "__main__":
    main()
