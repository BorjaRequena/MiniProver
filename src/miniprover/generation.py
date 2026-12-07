"""Autoregressive generation with a KV cache: prefill the prompt once, then decode
one token per step. Works on token ids only; tokenizer and chat template live elsewhere."""

from __future__ import annotations

import torch
from torch import Tensor

from .model import Transformer


def sample_next(
    logits: Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample the next token of each sequence from the logits of its last position.

    Args:
        logits (Tensor): The logits of the last position with shape (batch_size, vocab_size)
        temperature (float): Divides the logits before the softmax. 0 means greedy (argmax)
        top_k (int, optional): If given, sample only among the top_k largest logits
        generator (torch.Generator, optional): Random number generator, for reproducible sampling
    Returns:
        Tensor: The next token ids with shape (batch_size,)
    Raises:
        ValueError: If temperature is negative or top_k is less than 1
    """
    if temperature < 0:
        raise ValueError("Temperature must be equal or greater than 0")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be equal or greater than 1")

    if temperature == 0:
        return torch.argmax(logits, dim=-1)

    if top_k is not None:
        top_k = min(top_k, logits.size(-1))  # cap at vocab size
        top_k_values = torch.topk(logits, k=top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < top_k_values, float("-inf"))

    probs = torch.softmax(logits.float() / temperature, dim=-1)
    next_token_id = torch.multinomial(probs, num_samples=1, generator=generator)
    return next_token_id.squeeze(-1)


@torch.inference_mode()
def generate(
    model: Transformer,
    prompt: Tensor,
    max_new_tokens: int,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    eos_id: int | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Generate tokens autoregressively: prefill the prompt into the KV caches, then
    decode one token per step.

    All prompts in the batch must have the same length (no padding yet). After a
    sequence emits eos_id it keeps emitting eos_id; generation stops early once
    every sequence has finished.

    Args:
        model (Transformer): The model to sample from
        prompt (Tensor): The prompt token ids with shape (batch_size, prompt_len)
        max_new_tokens (int): The maximum number of tokens to generate per sequence
        temperature (float): Sampling temperature, see `sample_next`. 0 means greedy
        top_k (int, optional): Sample only among the top_k largest logits, see `sample_next`
        eos_id (int, optional): The end-of-sequence token id. If None, never stop early
        generator (torch.Generator, optional): Random number generator, for reproducible sampling
    Returns:
        Tensor: The prompt followed by the generated tokens, with shape
            (batch_size, prompt_len + n), where n <= max_new_tokens
    Raises:
        ValueError: If prompt_len + max_new_tokens exceeds the model's max_seq_len
    """
    batch_size, prompt_len = prompt.shape
    if prompt_len + max_new_tokens > model.config.max_seq_len:
        raise ValueError(
            "The total number of tokens exceeds the model's context window: "
            f"prompt length {prompt_len} + max_new_tokens {max_new_tokens} > max_seq_len {model.config.max_seq_len})"
        )

    params = next(model.parameters())
    kv_caches = model.new_kv_caches(batch_size, dtype=params.dtype, device=params.device)
    model_input = prompt

    done = torch.zeros(batch_size, dtype=torch.bool, device=params.device)
    tokens: list[Tensor] = []
    for _ in range(max_new_tokens):
        logits = model(model_input, kv_caches=kv_caches)
        next_token_ids = sample_next(
            logits[:, -1], temperature=temperature, top_k=top_k, generator=generator
        )

        if eos_id is not None:
            next_token_ids = next_token_ids.masked_fill(done, eos_id)
            done |= next_token_ids == eos_id
        model_input = next_token_ids.unsqueeze(1)
        tokens.append(model_input)

        if done.all():
            break

    return torch.cat([prompt, *tokens], dim=1)
