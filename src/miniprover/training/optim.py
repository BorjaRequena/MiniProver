"""AdamW parameter groups: which parameters get weight decay."""

from __future__ import annotations

from typing import Any

from torch import nn

MIN_PARAM_NDIM = 2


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
    for params in model.parameters():
        if not params.requires_grad:
            continue

        if params.ndim >= MIN_PARAM_NDIM:
            decayed_params.append(params)
        else:
            non_decayed_params.append(params)

    return [
        {"params": decayed_params, "weight_decay": weight_decay},
        {"params": non_decayed_params, "weight_decay": 0.0},
    ]
