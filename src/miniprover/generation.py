"""Autoregressive generation with a KV cache: prefill the prompt once, then decode
one token per step. Works on token ids only; tokenizer and chat template live elsewhere."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from .model import Transformer


def sample_next(
    logits: Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample the next token of each sequence from the logits of its last position.

    Args:
        logits (Tensor): The logits of the last position with shape (batch_size, vocab_size)
        temperature (float): Divides the logits before the softmax. 0 means greedy (argmax)
        top_k (int, optional): If given, sample only among the top_k largest logits
        top_p (float, optional): If given, sample among the smallest set of most likely tokens
            whose cumulative probability reaches top_p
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
    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError("top_p must be in the range (0, 1]")

    if temperature == 0:
        return torch.argmax(logits, dim=-1)

    logits = logits.float() / temperature

    # We can optimize this by sorting and cutting the size of the tensor with top_k and top_p
    # to prevent computing the softmax over the full vocabulary
    if top_k is not None:
        top_k = min(top_k, logits.size(-1))  # cap at vocab size
        top_k_values = torch.topk(logits, k=top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < top_k_values, float("-inf"))

    if top_p is not None:
        probs = logits.softmax(dim=-1)
        sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
        cumulative_probs = sorted_probs.cumsum(dim=-1)
        mass_before = cumulative_probs - sorted_probs
        mask = mass_before < top_p  # Keep the tokens whose mass before is still < top_p
        sorted_probs_masked = sorted_probs.masked_fill(~mask, 0)

        sorted_token_ids = torch.multinomial(
            sorted_probs_masked, num_samples=1, generator=generator
        )
        next_token_id = sorted_indices.gather(dim=-1, index=sorted_token_ids)
        return next_token_id.squeeze(-1)

    probs = logits.softmax(dim=-1)
    next_token_id = torch.multinomial(probs, num_samples=1, generator=generator)
    return next_token_id.squeeze(-1)


@torch.inference_mode()
def generate(
    model: Transformer,
    prompt: Tensor,
    max_new_tokens: int,
    *,
    pad_lengths: Tensor | None = None,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_id: int | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Generate tokens autoregressively: prefill the prompt into the KV caches, then
    decode one token per step.

    The prompts in the batch are assumed to be left-padded. After a
    sequence emits eos_id it keeps emitting eos_id. The generation stops early once
    every sequence has finished.

    Args:
        model (Transformer): The model to sample from
        prompt (Tensor): The prompt token ids with shape (batch_size, prompt_len)
        max_new_tokens (int): The maximum number of tokens to generate per sequence
        pad_lengths (Tensor, optional): The number of left padding tokens of each prompt
            with shape (batch_size,), e.g. from `left_pad`. Pad tokens are hidden from
            attention but still occupy the KV cache, so they count towards max_seq_len
        temperature (float): Sampling temperature, see `sample_next`. 0 means greedy
        top_k (int, optional): Sample only among the top_k largest logits, see `sample_next`
        top_p (float, optional): Sample only among the cumulative top_p largest logits, see `sample_next`
        eos_id (int, optional): The end-of-sequence token id. If None, never stop early
        generator (torch.Generator, optional): Random number generator, for reproducible sampling
    Returns:
        Tensor: The prompt (pad tokens included) followed by the generated tokens, with
            shape (batch_size, prompt_len + n), where n <= max_new_tokens
    Raises:
        ValueError: If prompt_len + max_new_tokens exceeds the model's max_seq_len, or if
            pad_lengths does not have shape (batch_size,) or leaves a row without real tokens
    """
    batch_size, prompt_len = prompt.shape
    if prompt_len + max_new_tokens > model.config.max_seq_len:
        raise ValueError(
            "The total number of tokens exceeds the model's context window: "
            f"prompt length {prompt_len} + max_new_tokens {max_new_tokens} > max_seq_len {model.config.max_seq_len})"
        )

    if pad_lengths is not None:
        if pad_lengths.shape != (batch_size,):
            raise ValueError(f"pad_lengths must have shape (batch_size,), got {pad_lengths.shape}.")
        if (pad_lengths < 0).any() or (pad_lengths >= prompt_len).any():
            raise ValueError(
                f"pad_lengths must be in the range [0, {prompt_len}) so that every row has "
                f"at least one real token, got {pad_lengths.tolist()}."
            )
        pad_lengths = pad_lengths.to(prompt.device)

    params = next(model.parameters())
    kv_caches = model.new_kv_caches(batch_size, dtype=params.dtype, device=params.device)
    model_input = prompt

    done = torch.zeros(batch_size, dtype=torch.bool, device=params.device)
    tokens: list[Tensor] = []
    for _ in range(max_new_tokens):
        logits = model(model_input, kv_caches=kv_caches, pad_lengths=pad_lengths)
        next_token_ids = sample_next(
            logits[:, -1], temperature=temperature, top_k=top_k, top_p=top_p, generator=generator
        )

        if eos_id is not None:
            next_token_ids = next_token_ids.masked_fill(done, eos_id)
            done |= next_token_ids == eos_id
        model_input = next_token_ids.unsqueeze(1)
        tokens.append(model_input)

        if done.all():
            break

    return torch.cat([prompt, *tokens], dim=1)


def left_pad(prompts: Sequence[Sequence[int]], pad_id: int) -> tuple[Tensor, Tensor]:
    """Left pad a list of prompts with the `pad_id`. Returns a rectangular tensor with
    the padded prompts and the number of padding tokens for each prompt.

    Args:
        prompts (Sequence[Sequence[int]]): The prompts to pad
        pad_id (int): The padding token id
    Returns:
        tuple[Tensor, Tensor]: The padded prompts (batch_size, max_length) and the number
            of padding tokens for each prompt (batch_size,)
    Raises:
        ValueError: If there are no prompts or any prompt is empty
    """
    if not prompts:
        raise ValueError("left_pad needs at least one prompt")

    prompt_lengths = torch.tensor([len(prompt) for prompt in prompts], dtype=torch.long)
    if (prompt_lengths == 0).any():
        raise ValueError("every prompt must have at least one token")

    max_length = prompt_lengths.max()
    pad_lengths = max_length - prompt_lengths
    padded_prompts = torch.tensor(
        [
            [pad_id] * pad + list(prompt)
            for prompt, pad in zip(prompts, pad_lengths.tolist(), strict=True)
        ],
        dtype=torch.long,
    )
    return padded_prompts, pad_lengths
