"""Build BRACE LLM Router SFT JSONL files from OOF action labels."""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import load_yaml_config, resolve_path
from agentic_cf_ctr.common.io_utils import read_parquet, write_json, write_jsonl
from agentic_cf_ctr.routing.router_sft_data import RouterSftBuildConfig, build_router_sft_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build BRACE Router SFT data.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke_test.yaml"))
    return parser.parse_args()


def _sft_config(raw: dict) -> RouterSftBuildConfig:
    allowed = set(RouterSftBuildConfig.__dataclass_fields__)
    return RouterSftBuildConfig(**{key: value for key, value in raw.items() if key in allowed})


def main() -> None:
    config = load_yaml_config(parse_args().config)
    router_dir = resolve_path(config["paths"]["router_dir"])
    router_dir.mkdir(parents=True, exist_ok=True)
    sft_dir = router_dir / "sft"
    sft_dir.mkdir(parents=True, exist_ok=True)

    train_table = read_parquet(router_dir / "router_calib_train_action_table_oof.parquet")
    input_tables = {
        split: read_parquet(router_dir / f"router_{split}_action_table.parquet")
        for split in ["val", "test"]
    }
    train_records, input_records, report = build_router_sft_records(
        train_table,
        input_tables,
        config=_sft_config(config.get("router_sft", {})),
    )

    write_jsonl(train_records, sft_dir / "router_train_sft.jsonl")
    for split, records in input_records.items():
        write_jsonl(records, sft_dir / f"router_{split}_inputs.jsonl")
    write_json(report, sft_dir / "router_sft_data_report.json")
    print(f"Router SFT train records: {len(train_records)}")
    for split, records in input_records.items():
        print(f"Router {split} input records: {len(records)}")
    print(f"Router SFT data directory: {sft_dir}")


if __name__ == "__main__":
    main()
