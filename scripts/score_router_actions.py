"""Score fixed BRACE Router actions by conditional log-likelihood."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from _common import load_yaml_config, resolve_path
from agentic_cf_ctr.common.io_utils import write_parquet
from agentic_cf_ctr.routing.actions import ACTIONS, ACTION_TO_CANDIDATE_OUTPUT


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
        raise ImportError(f"Missing optional Router scoring dependency '{install_name or import_name}'.")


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
            records.append(
                {
                    "sample_id": str(record.get("sample_id", "")),
                    "messages": [
                        {"role": str(message["role"]), "content": str(message["content"])}
                        for message in messages
                        if message.get("role") != "assistant"
                    ],
                }
            )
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score BRACE Router actions with the SFT adapter.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke_test.yaml"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--input_jsonl", type=Path, default=None)
    parser.add_argument("--output_parquet", type=Path, default=None)
    parser.add_argument("--model_name_or_path", default=None)
    parser.add_argument("--adapter_dir", type=Path, default=None)
    parser.add_argument("--max_seq_length", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--load_in_4bit", type=str2bool, default=None)
    return parser.parse_args()


def _candidate_text(tokenizer: Any, messages: list[dict[str, str]], output: str) -> tuple[str, str]:
    if getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": output}], tokenize=False, add_generation_prompt=False)
    else:
        prompt = format_prompt(tokenizer, messages)
        full = prompt + output
        eos = getattr(tokenizer, "eos_token", None)
        if eos and not full.endswith(eos):
            full += eos
    return prompt, full


def _missing_model_path(value: Any) -> bool:
    text = str(value or "")
    return not text or "LLM_MODEL_PATH" in text or text.startswith("${")


def _encode_candidate(tokenizer: Any, messages: list[dict[str, str]], output: str, max_seq_length: int) -> dict[str, list[int]]:
    prompt, full = _candidate_text(tokenizer, messages, output)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Chat template must preserve prompt tokens for conditional action scoring.")
    candidate_ids = full_ids[len(prompt_ids) :]
    if not candidate_ids:
        raise ValueError("Candidate action output produced no target tokens.")
    max_prompt_len = max_seq_length - len(candidate_ids)
    if max_prompt_len <= 0:
        raise ValueError("Candidate output exceeds max_seq_length.")
    if len(prompt_ids) > max_prompt_len:
        prompt_ids = prompt_ids[-max_prompt_len:]
    return {
        "input_ids": prompt_ids + candidate_ids,
        "attention_mask": [1] * (len(prompt_ids) + len(candidate_ids)),
        "labels": [-100] * len(prompt_ids) + candidate_ids,
    }


def _collate(features: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, Any]:
    import torch

    max_len = max(len(item["input_ids"]) for item in features)
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for item in features:
        pad_len = max_len - len(item["input_ids"])
        batch["input_ids"].append(item["input_ids"] + [pad_token_id] * pad_len)
        batch["attention_mask"].append(item["attention_mask"] + [0] * pad_len)
        batch["labels"].append(item["labels"] + [-100] * pad_len)
    return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def _candidate_nll(model: Any, batch: dict[str, Any]) -> list[float]:
    import torch

    output = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    logits = output.logits[:, :-1, :].contiguous()
    labels = batch["labels"][:, 1:].contiguous()
    loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
    token_losses = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1)).view(labels.size())
    valid = (labels != -100).float()
    return (token_losses * valid).sum(dim=1).detach().cpu().float().tolist()


def main() -> None:
    args = parse_args()
    require_package("torch")
    require_package("transformers")
    require_package("peft")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    config = load_yaml_config(args.config)
    router_dir = resolve_path(config["paths"]["router_dir"])
    prediction_dir = resolve_path(config["paths"]["prediction_dir"])
    sft_cfg = dict(config.get("router_sft", {}))
    input_jsonl = args.input_jsonl or resolve_path(sft_cfg.get("input_jsonl", router_dir / f"sft/router_{args.split}_inputs.jsonl"))
    output_parquet = args.output_parquet or prediction_dir / f"router_{args.split}_predictions.parquet"
    model_name_or_path = args.model_name_or_path or sft_cfg.get("model_name_or_path") or os.environ.get("LLM_MODEL_PATH")
    adapter_dir = args.adapter_dir or resolve_path(sft_cfg.get("adapter_dir", router_dir / "llm_router_adapter"))
    if _missing_model_path(model_name_or_path):
        raise ValueError("Set --model_name_or_path or LLM_MODEL_PATH before Router action scoring.")
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"Missing adapter_config.json in Router adapter directory: {adapter_dir}")

    load_in_4bit = bool(args.load_in_4bit if args.load_in_4bit is not None else sft_cfg.get("load_in_4bit", True))
    if load_in_4bit:
        require_package("bitsandbytes")
    quantization_config = None
    if load_in_4bit:
        quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    base_model = AutoModelForCausalLM.from_pretrained(model_name_or_path, quantization_config=quantization_config, torch_dtype=torch.float16, device_map="auto")
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()

    records = load_router_inputs(input_jsonl)
    batch_size = max(int(args.batch_size or sft_cfg.get("batch_size", 1)), 1)
    max_seq_length = int(args.max_seq_length or sft_cfg.get("max_seq_length", 1024))
    rows = []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            batch_records = records[start : start + batch_size]
            features = []
            refs = []
            for record in batch_records:
                for action in ACTIONS:
                    features.append(_encode_candidate(tokenizer, record["messages"], ACTION_TO_CANDIDATE_OUTPUT[action], max_seq_length))
                    refs.append((record["sample_id"], action))
            batch = _collate(features, tokenizer.pad_token_id)
            batch = {key: value.to(model.device) for key, value in batch.items()}
            nll_values = _candidate_nll(model, batch)
            by_sample = {record["sample_id"]: {} for record in batch_records}
            for (sample_id, action), nll in zip(refs, nll_values):
                by_sample[sample_id][action] = float(nll)
            for record in batch_records:
                nlls = by_sample[record["sample_id"]]
                ranked = sorted(nlls.items(), key=lambda item: item[1])
                best, best_nll = ranked[0]
                rows.append(
                    {
                        "sample_id": record["sample_id"],
                        "route_action": best,
                        "nll_base_only": nlls["base_only"],
                        "nll_light_agent": nlls["light_agent"],
                        "nll_full_agent": nlls["full_agent"],
                        "score_base_only": -nlls["base_only"],
                        "score_light_agent": -nlls["light_agent"],
                        "score_full_agent": -nlls["full_agent"],
                        "margin_top2": float(ranked[1][1] - best_nll),
                        "parse_success": True,
                    }
                )
    df = pd.DataFrame(rows)
    write_parquet(df, output_parquet)
    print(f"Router action scores written: {output_parquet}")
    print(f"Action distribution: {df['route_action'].value_counts().to_dict() if len(df) else {}}")


if __name__ == "__main__":
    main()
