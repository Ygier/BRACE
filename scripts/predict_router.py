"""Predict route_action with the trained BRACE LLM Router adapter."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
from pathlib import Path
from typing import Any

import pandas as pd

from _common import load_yaml_config, resolve_path
from agentic_cf_ctr.common.io_utils import write_parquet
from agentic_cf_ctr.routing.actions import ACTIONS, validate_action
from agentic_cf_ctr.routing.llm_router_parser import parse_router_output


def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    text = value.lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def require_package(import_name: str, install_name: str | None = None) -> None:
    if importlib.util.find_spec(import_name) is None:
        raise ImportError(
            f"Missing optional Router inference dependency '{install_name or import_name}'. "
            "Install the llm extras before LLM Router inference."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BRACE LLM Router inference.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke_test.yaml"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--input_jsonl", type=Path, default=None)
    parser.add_argument("--output_parquet", type=Path, default=None)
    parser.add_argument("--model_name_or_path", default=None)
    parser.add_argument("--adapter_dir", type=Path, default=None)
    parser.add_argument("--max_seq_length", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--load_in_4bit", type=str2bool, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--demo_action",
        choices=ACTIONS,
        default=None,
        help="Smoke-test mode: parse a fixed JSON action without loading an LLM.",
    )
    return parser.parse_args()


def load_router_inputs(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            messages = record.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"Line {line_number}: expected system/user messages.")
            clean_messages = [
                {"role": str(message["role"]), "content": str(message["content"])}
                for message in messages
                if message.get("role") != "assistant"
            ]
            records.append({"sample_id": str(record.get("sample_id", "")), "messages": clean_messages})
    if not records:
        raise ValueError(f"No router input records found: {path}")
    return records


def manual_chat_prompt(messages: list[dict[str, str]]) -> str:
    parts = [f"<|{message['role']}|>\n{message['content']}" for message in messages]
    parts.append("<|assistant|>\n")
    return "\n".join(parts).rstrip() + "\n"


def format_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return manual_chat_prompt(messages)


def _arg_or_cfg(args: argparse.Namespace, cfg: dict[str, Any], key: str, default: Any) -> Any:
    value = getattr(args, key)
    return value if value is not None else cfg.get(key, default)


def _missing_model_path(value: Any) -> bool:
    text = str(value or "")
    return not text or "LLM_MODEL_PATH" in text or text.startswith("${")


def _demo_predictions(records: list[dict[str, Any]], action: str) -> pd.DataFrame:
    validate_action(action)
    rows = []
    for record in records:
        parsed = parse_router_output(json.dumps({"route_action": action}, separators=(",", ":")))
        rows.append({"sample_id": record["sample_id"], "router_mode": "fixed_action_demo", **parsed})
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    router_dir = resolve_path(config["paths"]["router_dir"])
    prediction_dir = resolve_path(config["paths"]["prediction_dir"])
    sft_cfg = dict(config.get("router_sft", {}))
    input_jsonl = args.input_jsonl or resolve_path(sft_cfg.get("input_jsonl", router_dir / f"sft/router_{args.split}_inputs.jsonl"))
    output_parquet = args.output_parquet or prediction_dir / f"router_{args.split}_predictions.parquet"
    records = load_router_inputs(input_jsonl)

    if args.demo_action is not None:
        df = _demo_predictions(records, args.demo_action)
        write_parquet(df, output_parquet)
        print(f"Demo Router predictions written: {output_parquet}")
        print(f"Action distribution: {df['route_action'].value_counts().to_dict()}")
        return

    require_package("torch")
    require_package("transformers")
    require_package("peft")
    load_in_4bit = bool(_arg_or_cfg(args, sft_cfg, "load_in_4bit", True))
    if load_in_4bit:
        require_package("bitsandbytes")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    seed = int(_arg_or_cfg(args, sft_cfg, "seed", config.get("seed", 2026)))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model_name_or_path = args.model_name_or_path or sft_cfg.get("model_name_or_path") or os.environ.get("LLM_MODEL_PATH")
    adapter_dir = args.adapter_dir or resolve_path(sft_cfg.get("adapter_dir", router_dir / "llm_router_adapter"))
    if _missing_model_path(model_name_or_path):
        raise ValueError("Set --model_name_or_path or LLM_MODEL_PATH before LLM Router inference.")
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"Missing adapter_config.json in Router adapter directory: {adapter_dir}")

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    quantization_config = None
    if load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        quantization_config=quantization_config,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    rows = []
    batch_size = max(int(_arg_or_cfg(args, sft_cfg, "batch_size", 1)), 1)
    max_seq_length = int(_arg_or_cfg(args, sft_cfg, "max_seq_length", 1024))
    max_new_tokens = int(_arg_or_cfg(args, sft_cfg, "max_new_tokens", 64))
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            prompts = [format_prompt(tokenizer, record["messages"]) for record in batch]
            encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_seq_length)
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            input_width = int(encoded["input_ids"].shape[1])
            for record, sequence in zip(batch, generated):
                raw_output = tokenizer.decode(sequence[input_width:], skip_special_tokens=True).strip()
                rows.append({"sample_id": record["sample_id"], **parse_router_output(raw_output)})

    df = pd.DataFrame(rows)
    write_parquet(df, output_parquet)
    print(f"LLM Router predictions written: {output_parquet}")
    print(f"Parse success rate: {float(df['parse_success'].mean()) if len(df) else 0.0:.4f}")
    print(f"Action distribution: {df['route_action'].value_counts().to_dict() if len(df) else {}}")


if __name__ == "__main__":
    main()
