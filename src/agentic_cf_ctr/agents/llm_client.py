"""LLM client abstractions for evidence agents."""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from typing import Any


class BaseLLMClient(ABC):
    """Abstract text generation client."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate text from a prompt."""

    def generate_batch(self, prompts: list[str]) -> list[str]:
        """Generate text for a batch of prompts."""
        return [self.generate(prompt) for prompt in prompts]

    def count_tokens(self, text: str) -> int | None:
        """Best-effort token count; subclasses can override when a tokenizer exists."""
        return None

    def generation_metadata(self) -> dict[str, Any]:
        """Static generation metadata for debug cost accounting."""
        return {
            "model_name_or_path": getattr(self, "model_path", self.__class__.__name__),
            "max_new_tokens": getattr(self, "max_new_tokens", None),
            "temperature": getattr(self, "temperature", None),
            "top_p": getattr(self, "top_p", None),
            "dtype": getattr(self, "dtype_name", None),
        }

    def generate_with_metadata(
        self,
        prompt: str,
        *,
        agent_name: str,
        include_prompt_text: bool = False,
        include_raw_output_text: bool = False,
    ) -> dict[str, Any]:
        """Generate one prompt and return text plus best-effort cost metadata."""
        started_at = time.perf_counter()
        output = self.generate(prompt)
        elapsed_sec = time.perf_counter() - started_at
        input_tokens = self.count_tokens(prompt)
        output_tokens = self.count_tokens(output)
        total_tokens = (
            None
            if input_tokens is None or output_tokens is None
            else input_tokens + output_tokens
        )
        metadata = {
            "agent_name": agent_name,
            "prompt_template_version": "unknown",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "elapsed_sec": elapsed_sec,
            **self.generation_metadata(),
        }
        if include_prompt_text:
            metadata["prompt_text"] = prompt
        if include_raw_output_text:
            metadata["raw_output_text"] = output
        return {"text": output, "metadata": metadata}

    def generate_batch_with_metadata(
        self,
        prompts: list[str],
        *,
        agent_name: str,
        include_prompt_text: bool = False,
        include_raw_output_text: bool = False,
    ) -> list[dict[str, Any]]:
        """Generate a batch and return per-prompt text plus cost metadata."""
        return [
            self.generate_with_metadata(
                prompt,
                agent_name=agent_name,
                include_prompt_text=include_prompt_text,
                include_raw_output_text=include_raw_output_text,
            )
            for prompt in prompts
        ]


class MockLLMClient(BaseLLMClient):
    """Deterministic LLM mock for tests and dry runs."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def generate(self, prompt: str) -> str:
        self.calls.append(prompt)
        if "AGENT_KIND=short_term" in prompt:
            return json.dumps({"short_term_match": 4, "support": "support", "confidence": 0.72, "reason": "Mock short-term evidence."})
        if "AGENT_KIND=long_term" in prompt:
            return json.dumps({"long_term_match": 4, "preference_alignment": "high", "risk": "low", "confidence": 0.7, "reason": "Mock long-term evidence."})
        if "AGENT_KIND=collaborative_path" in prompt:
            return json.dumps({"collaborative_support": 4, "path_reliability": 3, "path_conflict": 2, "confidence": 0.68, "reason": "Mock collaborative evidence."})
        return "{}"


class TransformersLLMClient(BaseLLMClient):
    """Local Transformers client for Llama3.1-8B-Instruct."""

    def __init__(self, config: dict[str, Any]) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_path = config.get("model_path") or os.environ.get("LLM_MODEL_PATH")
        if not self.model_path:
            raise ValueError(
                "TransformersLLMClient requires config['model_path'] or the "
                "LLM_MODEL_PATH environment variable."
            )
        self.max_new_tokens = int(config.get("max_new_tokens", 512))
        self.temperature = float(config.get("temperature", 0.0))
        self.top_p = float(config.get("top_p", 1.0))
        self.do_sample = bool(config.get("do_sample", False))

        dtype_name = str(config.get("torch_dtype", "auto"))
        self.dtype_name = dtype_name
        torch_dtype: Any = "auto"
        if dtype_name == "bfloat16":
            torch_dtype = torch.bfloat16
        elif dtype_name == "float16":
            torch_dtype = torch.float16
        elif dtype_name == "float32":
            torch_dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            device_map=config.get("device_map", "auto"),
            torch_dtype=torch_dtype,
        )
        self.model.generation_config.do_sample = self.do_sample
        if self.do_sample:
            self.model.generation_config.temperature = self.temperature
            self.model.generation_config.top_p = self.top_p
        else:
            self.model.generation_config.temperature = None
            self.model.generation_config.top_p = None

    def _generation_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if self.do_sample:
            kwargs["temperature"] = self.temperature
            kwargs["top_p"] = self.top_p
        return kwargs

    def generate(self, prompt: str) -> str:
        return self.generate_batch([prompt])[0]

    def count_tokens(self, text: str) -> int | None:
        try:
            return int(len(self.tokenizer(text, add_special_tokens=False)["input_ids"]))
        except Exception:
            return None

    def generate_batch(self, prompts: list[str]) -> list[str]:
        messages = [
            [
                {"role": "system", "content": "Return exactly one valid JSON object. No markdown, no prose outside JSON, no trailing commas."},
                {"role": "user", "content": prompt},
            ]
            for prompt in prompts
        ]
        if getattr(self.tokenizer, "chat_template", None):
            prompt_texts = [
                self.tokenizer.apply_chat_template(
                    message,
                    add_generation_prompt=True,
                    tokenize=False,
                )
                for message in messages
            ]
            encoded = self.tokenizer(prompt_texts, padding=True, return_tensors="pt").to(self.model.device)
            with self._torch.inference_mode():
                output_ids = self.model.generate(
                    **encoded,
                    **self._generation_kwargs(),
                )
            input_width = encoded["input_ids"].shape[-1]
            return [
                self.tokenizer.decode(output[input_width:], skip_special_tokens=True)
                for output in output_ids
            ]

        encoded = self.tokenizer(prompts, padding=True, return_tensors="pt").to(self.model.device)
        with self._torch.inference_mode():
            output_ids = self.model.generate(
                **encoded,
                **self._generation_kwargs(),
            )
        input_width = encoded["input_ids"].shape[-1]
        return [
            self.tokenizer.decode(output[input_width:], skip_special_tokens=True)
            for output in output_ids
        ]

    def generate_batch_with_metadata(
        self,
        prompts: list[str],
        *,
        agent_name: str,
        include_prompt_text: bool = False,
        include_raw_output_text: bool = False,
    ) -> list[dict[str, Any]]:
        messages = [
            [
                {"role": "system", "content": "Return exactly one valid JSON object. No markdown, no prose outside JSON, no trailing commas."},
                {"role": "user", "content": prompt},
            ]
            for prompt in prompts
        ]
        if getattr(self.tokenizer, "chat_template", None):
            prompt_texts = [
                self.tokenizer.apply_chat_template(
                    message,
                    add_generation_prompt=True,
                    tokenize=False,
                )
                for message in messages
            ]
        else:
            prompt_texts = prompts

        encoded = self.tokenizer(prompt_texts, padding=True, return_tensors="pt").to(self.model.device)
        started_at = time.perf_counter()
        with self._torch.inference_mode():
            output_ids = self.model.generate(
                **encoded,
                **self._generation_kwargs(),
            )
        elapsed_sec = time.perf_counter() - started_at
        input_width = encoded["input_ids"].shape[-1]
        outputs = [
            self.tokenizer.decode(output[input_width:], skip_special_tokens=True)
            for output in output_ids
        ]

        attention_mask = encoded.get("attention_mask")
        input_token_counts: list[int | None] = []
        for index in range(len(prompts)):
            try:
                if attention_mask is not None:
                    input_token_counts.append(int(attention_mask[index].sum().item()))
                else:
                    input_token_counts.append(int(encoded["input_ids"].shape[-1]))
            except Exception:
                input_token_counts.append(None)

        metadata_base = self.generation_metadata()
        per_prompt_elapsed = elapsed_sec / max(len(prompts), 1)
        results = []
        for prompt, prompt_text, output, input_tokens in zip(
            prompts,
            prompt_texts,
            outputs,
            input_token_counts,
        ):
            output_tokens = self.count_tokens(output)
            total_tokens = (
                None
                if input_tokens is None or output_tokens is None
                else input_tokens + output_tokens
            )
            metadata = {
                "agent_name": agent_name,
                "prompt_template_version": "unknown",
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "elapsed_sec": per_prompt_elapsed,
                **metadata_base,
            }
            if include_prompt_text:
                metadata["prompt_text"] = prompt_text
            if include_raw_output_text:
                metadata["raw_output_text"] = output
            results.append({"text": output, "metadata": metadata})
        return results


def build_llm_client(config: dict[str, Any]) -> BaseLLMClient:
    backend = config.get("backend", "mock")
    if backend == "mock":
        return MockLLMClient()
    if backend == "transformers":
        return TransformersLLMClient(config)
    raise ValueError(f"Unsupported LLM backend: {backend}")
