"""Train the BRACE LLM Router with LoRA/QLoRA supervised fine-tuning."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from _common import load_yaml_config, resolve_path


DEFAULT_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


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
            f"Missing optional Router SFT dependency '{install_name or import_name}'. "
            "Install the llm extras before training the BRACE LLM Router."
        )


@dataclass
class RouterFineTuningExample:
    sample_id: str
    messages: list[dict[str, str]]
    metadata: dict[str, Any]


def load_examples(path: Path) -> list[RouterFineTuningExample]:
    if not path.exists():
        raise FileNotFoundError(f"Router SFT JSONL not found: {path}")
    examples = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        messages = record.get("messages")
        if not isinstance(messages, list) or len(messages) < 3:
            raise ValueError(f"Line {line_number}: expected system/user/assistant messages.")
        if messages[-1].get("role") != "assistant":
            raise ValueError(f"Line {line_number}: final message must be assistant.")
        assistant = json.loads(str(messages[-1].get("content", "")))
        if assistant.get("route_action") not in {"base_only", "light_agent", "full_agent"}:
            raise ValueError(f"Line {line_number}: invalid route_action.")
        examples.append(
            RouterFineTuningExample(
                sample_id=str(record.get("sample_id", "")),
                messages=[{"role": str(m["role"]), "content": str(m["content"])} for m in messages],
                metadata=dict(record.get("metadata", {})),
            )
        )
    if not examples:
        raise ValueError(f"No Router SFT examples found in {path}")
    return examples


def _manual_format(messages: list[dict[str, str]], *, include_assistant: bool) -> str:
    selected = messages if include_assistant else messages[:-1]
    parts = [f"<|{message['role']}|>\n{message['content']}" for message in selected]
    if not include_assistant:
        parts.append("<|assistant|>\n")
    return "\n".join(parts).rstrip() + "\n"


def format_sft_text(tokenizer: Any, messages: list[dict[str, str]]) -> tuple[str, str]:
    prompt_messages = messages[:-1]
    if getattr(tokenizer, "chat_template", None):
        prompt_text = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
        full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    else:
        prompt_text = _manual_format(messages, include_assistant=False)
        full_text = _manual_format(messages, include_assistant=True)
    eos = getattr(tokenizer, "eos_token", None)
    if eos and not full_text.endswith(eos):
        full_text += eos
    return prompt_text, full_text


class RouterFineTuningDataset:
    """Tokenized SFT dataset with labels only on the assistant span."""

    def __init__(self, examples: list[RouterFineTuningExample], tokenizer: Any, max_seq_length: int) -> None:
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]
        prompt_text, full_text = format_sft_text(self.tokenizer, example.messages)
        full_ids = list(self.tokenizer(full_text, add_special_tokens=False)["input_ids"])
        prompt_ids = list(self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
        if full_ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError("Chat template must preserve the prompt prefix for assistant-only SFT.")
        target_ids = full_ids[len(prompt_ids):]
        if not target_ids or len(target_ids) >= self.max_seq_length:
            raise ValueError("Action target must fit the SFT sequence budget.")
        prompt_ids = prompt_ids[-(self.max_seq_length-len(target_ids)):]
        input_ids = prompt_ids + target_ids
        attention_mask = [1] * len(input_ids)
        labels = [-100] * len(prompt_ids) + target_ids
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


class RouterDataCollator:
    def __init__(self, tokenizer: Any) -> None:
        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_length = max(len(feature["input_ids"]) for feature in features)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for feature in features:
            pad_len = max_length - len(feature["input_ids"])
            batch["input_ids"].append(feature["input_ids"] + [self.pad_token_id] * pad_len)
            batch["attention_mask"].append(feature["attention_mask"] + [0] * pad_len)
            batch["labels"].append(feature["labels"] + [-100] * pad_len)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def resolve_target_modules(model: Any, requested: list[str]) -> list[str]:
    available = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    selected = [name for name in requested if name in available]
    if not selected:
        raise ValueError(f"None of the requested LoRA target modules exist: {requested}")
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the BRACE LLM Router with LoRA/QLoRA SFT.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke_test.yaml"))
    parser.add_argument("--train_jsonl", type=Path, default=None)
    parser.add_argument("--model_name_or_path", default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--resume_from_checkpoint", default=None)
    parser.add_argument("--max_seq_length", type=int, default=None)
    parser.add_argument("--num_train_epochs", type=float, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--per_device_train_batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--lora_r", type=int, default=None)
    parser.add_argument("--lora_alpha", type=int, default=None)
    parser.add_argument("--lora_dropout", type=float, default=None)
    parser.add_argument("--load_in_4bit", type=str2bool, default=None)
    parser.add_argument("--fp16", type=str2bool, default=None)
    parser.add_argument("--bf16", type=str2bool, default=None)
    parser.add_argument("--logging_steps", type=int, default=None)
    parser.add_argument("--save_steps", type=int, default=None)
    parser.add_argument("--target_modules", default=None)
    return parser.parse_args()


def _arg_or_config(args: argparse.Namespace, cfg: dict[str, Any], key: str, default: Any) -> Any:
    value = getattr(args, key)
    return value if value is not None else cfg.get(key, default)


def _missing_model_path(value: Any) -> bool:
    text = str(value or "")
    return not text or "LLM_MODEL_PATH" in text or text.startswith("${")


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    router_dir = resolve_path(config["paths"]["router_dir"])
    sft_cfg = dict(config.get("router_sft", {}))
    seed = int(config.get("seed", 2026))
    model_name_or_path = args.model_name_or_path or sft_cfg.get("model_name_or_path") or os.environ.get("LLM_MODEL_PATH")
    if _missing_model_path(model_name_or_path):
        raise ValueError("Set --model_name_or_path or LLM_MODEL_PATH before Router SFT training.")
    train_jsonl = args.train_jsonl or resolve_path(sft_cfg.get("train_jsonl", router_dir / "sft/router_train_sft.jsonl"))
    output_dir = args.output_dir or resolve_path(sft_cfg.get("adapter_dir", router_dir / "llm_router_adapter"))

    require_package("torch")
    require_package("transformers")
    require_package("peft")
    load_in_4bit = bool(_arg_or_config(args, sft_cfg, "load_in_4bit", True))
    if load_in_4bit:
        require_package("bitsandbytes")

    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_seed(seed)
    examples = load_examples(train_jsonl)
    print(f"Loaded Router SFT examples: {len(examples)} from {train_jsonl}")

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bf16 = bool(_arg_or_config(args, sft_cfg, "bf16", False))
    fp16 = bool(_arg_or_config(args, sft_cfg, "fp16", True))
    quantization_config = None
    if load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        quantization_config=quantization_config,
        torch_dtype=torch.bfloat16 if bf16 else torch.float16,
        device_map="auto" if load_in_4bit else None,
    )
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if load_in_4bit:
        model = prepare_model_for_kbit_training(model)

    requested_targets = [
        item.strip()
        for item in str(_arg_or_config(args, sft_cfg, "target_modules", ",".join(DEFAULT_TARGET_MODULES))).split(",")
        if item.strip()
    ]
    target_modules = resolve_target_modules(model, requested_targets)
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(_arg_or_config(args, sft_cfg, "lora_r", 16)),
            lora_alpha=int(_arg_or_config(args, sft_cfg, "lora_alpha", 32)),
            lora_dropout=float(_arg_or_config(args, sft_cfg, "lora_dropout", 0.05)),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        ),
    )
    model.print_trainable_parameters()

    dataset = RouterFineTuningDataset(
        examples,
        tokenizer=tokenizer,
        max_seq_length=int(_arg_or_config(args, sft_cfg, "max_seq_length", 1024)),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=float(_arg_or_config(args, sft_cfg, "num_train_epochs", 3)),
        learning_rate=float(_arg_or_config(args, sft_cfg, "learning_rate", 2e-4)),
        per_device_train_batch_size=int(_arg_or_config(args, sft_cfg, "per_device_train_batch_size", 1)),
        gradient_accumulation_steps=int(_arg_or_config(args, sft_cfg, "gradient_accumulation_steps", 8)),
        logging_steps=int(_arg_or_config(args, sft_cfg, "logging_steps", 10)),
        save_steps=int(_arg_or_config(args, sft_cfg, "save_steps", 200)),
        save_total_limit=2,
        fp16=bool(fp16 and not bf16),
        bf16=bool(bf16),
        optim="paged_adamw_8bit" if load_in_4bit else "adamw_torch",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        report_to=[],
        remove_unused_columns=False,
        gradient_checkpointing=True,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=dataset, data_collator=RouterDataCollator(tokenizer), tokenizer=tokenizer)
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    with (output_dir / "router_sft_training_config.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "train_jsonl": str(train_jsonl),
                "output_dir": str(output_dir),
                "num_examples": len(examples),
                "target_modules": target_modules,
                "train_metrics": result.metrics,
            },
            file,
            indent=2,
        )
        file.write("\n")
    print(f"BRACE LLM Router adapter saved to: {output_dir}")


if __name__ == "__main__":
    main()
