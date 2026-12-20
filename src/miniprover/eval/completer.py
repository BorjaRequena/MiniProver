"""Local Transformer adapter implementing the `Completer` protocol.

This is the only module in `miniprover.eval` that knows about PyTorch, KV-cached
generation, tokenization, or chat templates.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch

from ..data.chat import extract_completion, render_prompt
from ..generation import generate, left_pad
from ..model import Transformer
from ..tokenizer import BOS, CharTokenizer

PromptFormat = Literal["chat", "plain"]


@dataclass(frozen=True)
class SamplingConfig:
    """Decoding hyperparameters for `ModelCompleter`."""

    temperature: float = 0.8
    top_k: int | None = None
    top_p: float | None = None
    max_new_tokens: int = 300
    batch_size: int = 64
    seed: int = 0
    prompt_format: PromptFormat = "chat"

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError(f"temperature must be non-negative, got {self.temperature}")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {self.top_k}")
        if self.top_p is not None and not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, got {self.max_new_tokens}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {self.batch_size}")

    def validate_n_samples(self, n_samples: int) -> None:
        if n_samples < 1:
            raise ValueError(f"n_samples must be at least 1, got {n_samples}")
        if self.temperature == 0 and n_samples > 1:
            raise ValueError(
                "greedy decoding (temperature=0) produces identical samples; use n_samples=1"
            )


def format_prompt(prompt: str, prompt_format: PromptFormat) -> str:
    """Wrap a raw task prompt in either the SFT chat template or plain mid-train format."""
    if prompt_format == "chat":
        return render_prompt(prompt)
    if prompt_format == "plain":
        return f"{BOS}{prompt}\n"
    raise ValueError(f"unknown prompt format: {prompt_format!r}")


class ModelCompleter:
    """Batched KV-cached `Completer` over a `Transformer` and `CharTokenizer`."""

    def __init__(
        self,
        model: Transformer,
        tokenizer: CharTokenizer,
        sampling: SamplingConfig | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.sampling = sampling or SamplingConfig()

    def complete(self, prompts: Sequence[str], n_samples: int) -> list[list[str]]:
        self.sampling.validate_n_samples(n_samples)
        if not prompts:
            return []

        device = next(self.model.parameters()).device
        encoded = [
            self.tokenizer.encode(format_prompt(prompt, self.sampling.prompt_format))
            for prompt in prompts
        ]
        # Flatten (prompt, sample) pairs so every GPU batch stays full even when
        # len(prompts) < batch_size.
        flat_prompts = [ids for ids in encoded for _ in range(n_samples)]
        generator = torch.Generator(device=device).manual_seed(self.sampling.seed)
        was_training = self.model.training
        self.model.eval()

        flat_completions: list[str] = []
        try:
            for start in range(0, len(flat_prompts), self.sampling.batch_size):
                chunk = flat_prompts[start : start + self.sampling.batch_size]
                padded, pad_lengths = left_pad(chunk, self.tokenizer.pad_id)
                prompt_len = padded.shape[1]
                generated = generate(
                    self.model,
                    padded.to(device),
                    self.sampling.max_new_tokens,
                    pad_lengths=pad_lengths.to(device),
                    temperature=self.sampling.temperature,
                    top_k=self.sampling.top_k,
                    top_p=self.sampling.top_p,
                    eos_id=self.tokenizer.eos_id,
                    generator=generator,
                )
                flat_completions.extend(
                    extract_completion(self.tokenizer.decode(row))
                    for row in generated[:, prompt_len:].tolist()
                )
        finally:
            self.model.train(was_training)

        return [flat_completions[i * n_samples : (i + 1) * n_samples] for i in range(len(prompts))]
