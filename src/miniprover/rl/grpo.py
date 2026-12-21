"""GRPO primitives: group-relative advantages and clipped policy-gradient loss.

Supports vanilla GRPO alongside the standard post-training fixes:
- Dr. GRPO: optional removal of per-group std division (`normalize_std=False`)
- DAPO Clip-Higher: asymmetric clip bounds (`clip_low`, `clip_high`)
- Token-level vs sequence-level loss aggregation (`loss_type`)
- Schulman's unbiased non-negative k3 KL penalty (`ref_logprobs`, `kl_coef`)
- CISPO: clipped importance-sampling weights with stop-gradient (`use_cispo=True`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

LossType = Literal["token", "sequence"]


@dataclass(frozen=True)
class GRPOLossStats:
    """Loss tensor (for `.backward()`) plus detached scalar diagnostics."""

    loss: Tensor  # differentiable scalar: policy_loss + kl_coef * kl
    policy_loss: Tensor  # detached scalar
    kl: Tensor  # detached scalar (0.0 when ref_logprobs is None)
    clip_frac: Tensor  # detached fraction of active tokens whose ratio was clipped


def _require_shape(expected: tuple[int, ...], **tensors: Tensor | None) -> None:
    """Fail fast on shape mismatches that PyTorch would otherwise silently broadcast."""
    for name, tensor in tensors.items():
        if tensor is not None and tuple(tensor.shape) != expected:
            raise ValueError(f"{name} shape {tuple(tensor.shape)} != expected {expected}")


def group_advantages(
    rewards: Tensor,
    *,
    normalize_std: bool = True,
    eps: float = 1e-8,
) -> Tensor:
    """Compute group-relative advantages for each prompt's G rollouts.

    Args:
        rewards (Tensor): Scalar rewards of shape (n_prompts, group_size).
        normalize_std (bool): If True (vanilla GRPO), divide centered rewards by
            the group's population standard deviation (`unbiased=False`) plus `eps`.
            If False (Dr. GRPO), return centered rewards `rewards - mean`.
        eps (float): Positive stabilizer added to std when `normalize_std` is True.
    Returns:
        Tensor: Float32 advantages of shape (n_prompts, group_size). Groups whose
            rewards are all equal get exact zeros.
    Raises:
        ValueError: If `rewards` is not a non-empty 2-D tensor.
    """
    if rewards.ndim != 2 or rewards.numel() == 0:  # noqa: PLR2004
        raise ValueError(
            f"rewards must be a non-empty 2-D tensor (n_prompts, group_size), got {tuple(rewards.shape)}"
        )

    r = rewards.float()
    centered = r - r.mean(dim=-1, keepdim=True)
    if not normalize_std:
        return centered
    std = r.std(dim=-1, unbiased=False, keepdim=True)
    return centered / (std + eps)


def grpo_loss(
    logprobs: Tensor,
    old_logprobs: Tensor,
    advantages: Tensor,
    mask: Tensor,
    *,
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    loss_type: LossType = "token",
    ref_logprobs: Tensor | None = None,
    kl_coef: float = 0.0,
    use_cispo: bool = False,
) -> GRPOLossStats:
    """Clipped policy-gradient loss (GRPO / DAPO / Dr. GRPO / CISPO) with optional k3 KL.

    All computations happen in fp32. Masked positions (`mask == False`) contribute
    neither loss nor gradient. An all-False mask returns zero loss with finite zero
    gradients. Hyperparameter ranges are validated at the config boundary
    (`GRPOAlgoConfig`); this function guards only tensor shapes against silent
    broadcasting bugs.

    Args:
        logprobs (Tensor): Current policy log-probs log pi_theta(a_t | s_t), shape (B, T).
        old_logprobs (Tensor): Behavior policy log-probs log pi_old(a_t | s_t), shape (B, T).
        advantages (Tensor): Per-sequence advantage A_i, shape (B,). Broadcast across T.
        mask (Tensor): Boolean (or 0/1) mask of active completion tokens, shape (B, T).
        clip_low (float): Lower clip margin in [0, 1]; ratio lower bound is `1 - clip_low`.
        clip_high (float): Non-negative upper clip margin; ratio upper bound is `1 + clip_high`.
            Setting `clip_high > clip_low` is DAPO's Clip-Higher.
        loss_type (LossType): `"token"` averages over all active tokens in the batch
            (DAPO / Dr. GRPO); `"sequence"` averages each non-empty sequence's mean
            over active sequences (original GRPO).
        ref_logprobs (Tensor, optional): Reference policy log-probs, shape (B, T).
            When provided, adds `kl_coef * mean(exp(ref - curr) - (ref - curr) - 1)`.
        kl_coef (float): Non-negative weight on the k3 KL penalty.
        use_cispo (bool): If False, use PPO/GRPO pessimistic clipped surrogate
            `-min(r * A, clip(r) * A)`. If True, use CISPO: stop-gradient clipped
            importance weights `-clip(r.detach()) * A * logprobs`, keeping a bounded
            gradient even on clipped tokens.
    Returns:
        GRPOLossStats: Differentiable `loss` plus detached `policy_loss`, `kl`, `clip_frac`.
    Raises:
        ValueError: If tensor shapes do not agree or `loss_type` is unknown.
    """
    if logprobs.ndim != 2:  # noqa: PLR2004
        raise ValueError(f"logprobs must be 2-D (B, T), got {tuple(logprobs.shape)}")
    _require_shape(
        tuple(logprobs.shape),
        old_logprobs=old_logprobs,
        mask=mask,
        ref_logprobs=ref_logprobs,
    )
    _require_shape((logprobs.shape[0],), advantages=advantages)

    curr = logprobs.float()
    old = old_logprobs.detach().float()
    adv = advantages.detach().float().unsqueeze(-1)  # (B, 1)
    active_f = mask.bool().float()

    # Importance sampling ratio pi_theta / pi_old; clamp log-ratio to prevent exp overflow.
    log_ratio = (curr - old).clamp(min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    low, high = 1.0 - clip_low, 1.0 + clip_high
    clipped_ratio = torch.clamp(ratio, min=low, max=high)

    if use_cispo:
        per_token_pg = -(clipped_ratio.detach() * adv * curr)
        clipped = (ratio < low) | (ratio > high)
    else:
        unclipped = ratio * adv
        bounded = clipped_ratio * adv
        per_token_pg = -torch.minimum(unclipped, bounded)
        clipped = bounded < unclipped

    policy_loss = _reduce(per_token_pg, active_f, loss_type)
    if ref_logprobs is not None:
        log_r = (ref_logprobs.detach().float() - curr).clamp(min=-20.0, max=20.0)
        kl = _reduce(torch.exp(log_r) - log_r - 1.0, active_f, loss_type)
    else:
        kl = torch.zeros((), device=curr.device, dtype=torch.float32)

    clip_frac = (clipped.float() * active_f).sum() / active_f.sum().clamp(min=1.0)
    total_loss = policy_loss + kl_coef * kl

    return GRPOLossStats(
        loss=total_loss,
        policy_loss=policy_loss.detach(),
        kl=kl.detach(),
        clip_frac=clip_frac.detach(),
    )


def _reduce(values: Tensor, active_f: Tensor, loss_type: LossType) -> Tensor:
    """Aggregate masked per-token values either over all active tokens or per sequence."""
    masked = values * active_f
    if loss_type == "token":
        return masked.sum() / active_f.sum().clamp(min=1.0)
    if loss_type == "sequence":
        seq_counts = active_f.sum(dim=-1)
        non_empty = (seq_counts > 0).float()
        seq_means = masked.sum(dim=-1) / seq_counts.clamp(min=1.0)
        return (seq_means * non_empty).sum() / non_empty.sum().clamp(min=1.0)
    raise ValueError(f"loss_type must be 'token' or 'sequence', got {loss_type!r}")
