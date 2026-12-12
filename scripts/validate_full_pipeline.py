"""Dry-run validation for full BRACE pipeline configuration."""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path

from _common import load_yaml_config


REQUIRED_STAGES = [
    "prepare_data",
    "train_base",
    "build_graph",
    "extract_paths",
    "build_preaction_features",
    "generate_agent_evidence_transformers",
    "train_calibrators",
    "build_router_labels",
    "build_router_sft_data",
    "train_llm_router_sft",
    "constrained_action_likelihood_argmax",
    "conditional_inference",
    "evaluate",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate full BRACE pipeline settings without heavy execution.")
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def _optional_package(name: str) -> str:
    return "available" if importlib.util.find_spec(name) is not None else "not installed"


def _missing_model_path(value: str | None) -> bool:
    text = str(value or "")
    return not text or "LLM_MODEL_PATH" in text or text.startswith("${")


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    dataset = config["dataset"]
    base = config["base_ctr"]
    agent = config.get("agent", {})
    router_sft = config.get("router_sft", {})
    model_path = agent.get("model_path") or router_sft.get("model_name_or_path") or os.environ.get("LLM_MODEL_PATH")
    if _missing_model_path(model_path):
        raise ValueError("Full BRACE dry-run requires LLM_MODEL_PATH or model path entries in the config.")

    print("Full BRACE dry-run configuration")
    print(f"  config={args.config}")
    print(f"  dataset={dataset['name']}")
    print(
        "  split=train/val/test "
        f"{dataset['train_ratio']}:{dataset['val_ratio']}:{dataset['test_ratio']}, "
        f"calib_ratio={dataset['calib_ratio']}"
    )
    print(
        "  deepfm="
        f"embedding_dim={base['embedding_dim']}, hidden_units={base['hidden_units']}, "
        f"batch_size={base['batch_size']}, max_history_len={base['max_history_len']}, "
        f"monitor_metric={base['monitor_metric']}"
    )
    print(f"  LLM_MODEL_PATH/configured_model={model_path}")
    print(f"  agent_backend={agent.get('backend', 'transformers')}, temperature={agent.get('temperature', 0.0)}, do_sample={agent.get('do_sample', False)}")
    print(f"  router_sft_adapter_dir={router_sft.get('adapter_dir')}")
    print("  optional_dependencies:")
    for package in ["torch", "transformers", "peft", "bitsandbytes", "fastparquet"]:
        print(f"    {package}: {_optional_package(package)}")
    print("  planned_stages:")
    for stage in REQUIRED_STAGES:
        print(f"    - {stage}")


if __name__ == "__main__":
    main()
