"""AdamW and its parameter groups: which parameters get weight decay."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .config import OptimConfig

MIN_DECAY_NDIM = 2


def build_optimizer(model: nn.Module, config: OptimConfig) -> torch.optim.AdamW:
    """AdamW over `param_groups(model)`. Its lr is a placeholder: train_step sets it every step."""
    return torch.optim.AdamW(
        param_groups(model, config.weight_decay),
        lr=0.0,
        betas=(config.beta1, config.beta2),
        eps=config.eps,
        fused=True,
    )


def param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """Split the model's trainable parameters into a decayed and a non-decayed group.

    Matrices (ndim >= 2: linear weights, the embedding) are decayed, while vectors
    (ndim < 2: norm gains, biases) are not. Every trainable parameter appears in
    exactly one group, once, including weights shared between modules.
    Frozen parameters (requires_grad=False) are left out.

    Args:
        model (nn.Module): The model whose parameters are grouped
        weight_decay (float): The decay of the first group
    Returns:
        list[dict]: [{"params": [...], "weight_decay": weight_decay},
            {"params": [...], "weight_decay": 0.0}], ready for torch.optim.AdamW
    """
    decayed_params = []
    non_decayed_params = []
    for param in model.parameters():
        if not param.requires_grad:
            continue

        if param.ndim >= MIN_DECAY_NDIM:
            decayed_params.append(param)
        else:
            non_decayed_params.append(param)

    return [
        {"params": decayed_params, "weight_decay": weight_decay},
        {"params": non_decayed_params, "weight_decay": 0.0},
    ]
