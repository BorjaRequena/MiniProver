"""Token log-probabilities, Shannon entropy, and completion masking for RL rollouts.

All operations align `logits[:, :-1]` with next-token targets `tokens[:, 1:]` and run
in fp32 so importance ratios and KL penalties stay numerically stable under bf16 AMP.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def completion_mask(tokens: Tensor, *, prompt_len: int, eos_id: int) -> Tensor:
    """Boolean mask of active completion tokens aligned with `targets = tokens[:, 1:]`.

    A completion starts at index `prompt_len` in `tokens` (index `prompt_len - 1` in
    `targets`). Every generated token up to and including the *first* `eos_id` is
    active; any repeated `eos_id` tokens appended after the first `eos_id` (by batched
    `generate`) are masked out.

    Args:
        tokens (Tensor): Full sequences `(prompt || completion)` of shape `(B, L)`.
        prompt_len (int): Width of the left-padded prompt prefix in `tokens` (>= 1).
        eos_id (int): End-of-sequence token id.
    Returns:
        Tensor: Boolean mask of shape `(B, L - 1)`.
    Raises:
        ValueError: If `tokens` is not 2-D, `L < 2`, or `prompt_len` is out of `[1, L]`.
    """
    if tokens.ndim != 2 or tokens.shape[1] < 2:  # noqa: PLR2004
        raise ValueError(f"tokens must be 2-D with seq_len >= 2, got {tuple(tokens.shape)}")
    batch_size, seq_len = tokens.shape
    if not 1 <= prompt_len <= seq_len:
        raise ValueError(f"prompt_len must be in [1, {seq_len}], got {prompt_len}")

    mask = torch.zeros(batch_size, seq_len - 1, dtype=torch.bool, device=tokens.device)
    if prompt_len == seq_len:
        return mask

    gen = tokens[:, prompt_len:]  # (B, gen_len)
    is_eos = (gen == eos_id).to(torch.int64)
    # Number of EOS tokens strictly before each position: 0 up through the first EOS.
    eos_before = is_eos.cumsum(dim=-1) - is_eos
    mask[:, prompt_len - 1 :] = eos_before == 0
    return mask


def sequence_logprobs_and_entropy(
    logits: Tensor,
    tokens: Tensor,
    *,
    temperature: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Per-position log-probability of the realized next token and next-token entropy.

    Args:
        logits (Tensor): Raw model logits of shape `(B, L, V)`.
        tokens (Tensor): Realized token ids of shape `(B, L)`.
        temperature (float): Sampling temperature (> 0) used to define the policy
            distribution `softmax(logits / temperature)`.
    Returns:
        tuple[Tensor, Tensor]:
            - `logprobs`: float32 `log pi(tokens[:, t+1] | tokens[:, :t+1])`, shape `(B, L - 1)`
            - `entropy`: float32 Shannon entropy `H(pi(. | tokens[:, :t+1]))`, shape `(B, L - 1)`
    Raises:
        ValueError: If shapes do not match or `L < 2`.
    """
    if logits.ndim != 3 or logits.shape[1] < 2:  # noqa: PLR2004
        raise ValueError(f"logits must be 3-D (B, L, V) with L >= 2, got {tuple(logits.shape)}")
    if tokens.shape != logits.shape[:2]:
        raise ValueError(
            f"tokens shape {tuple(tokens.shape)} != logits[:2] {tuple(logits.shape[:2])}"
        )

    scaled = logits[:, :-1, :].float() / temperature  # (B, L - 1, V)
    log_probs = F.log_softmax(scaled, dim=-1)
    targets = tokens[:, 1:].long()  # (B, L - 1)
    taken_logprobs = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

    # H(p) = -sum_v p_v log p_v; clamp exp*log via torch.where for 0 * (-inf) safety.
    probs = torch.exp(log_probs)
    entropy = -torch.where(probs > 0, probs * log_probs, torch.zeros_like(log_probs)).sum(dim=-1)
    return taken_logprobs, entropy
