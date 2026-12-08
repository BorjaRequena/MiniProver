"""Next-token cross-entropy, shared by pre-training, mid-training and SFT.

The phases differ only in the loss mask: none for pre-training, 1 on the
completion for SFT (see `data.chat.encode_sft`).
"""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor


def cross_entropy_loss(logits: Tensor, targets: Tensor, loss_mask: Tensor | None = None) -> Tensor:
    """Mean cross-entropy over the target tokens that are trained on.

    Args:
        logits (Tensor): The next-token logits with shape (batch_size, seq_len, vocab_size)
        targets (Tensor): The target token ids with shape (batch_size, seq_len)
        loss_mask (Tensor, optional): 1 (or True) where a target is trained on, 0 elsewhere,
            with shape (batch_size, seq_len). None trains on every target
    Returns:
        Tensor: A scalar fp32 loss. 0 if the mask selects no token
    Raises:
        ValueError: If the shapes of logits, targets and loss_mask do not agree.
    """
    if targets.ndim != 2 or logits.shape[:-1] != targets.shape:  # noqa: PLR2004
        raise ValueError(
            "expected logits of shape (batch_size, seq_len, vocab_size) and targets of shape "
            f"(batch_size, seq_len), got {tuple(logits.shape)} and {tuple(targets.shape)}"
        )
    if loss_mask is not None and loss_mask.shape != targets.shape:
        raise ValueError(
            f"loss_mask shape {tuple(loss_mask.shape)} does not match "
            f"targets shape {tuple(targets.shape)}"
        )

    if loss_mask is not None:
        loss_mask = loss_mask.bool()
        logits = logits[loss_mask]
        targets = targets[loss_mask]

    logits_flattened = logits.reshape(-1, logits.shape[-1]).float()
    targets_flattened = targets.reshape(-1).long()
    total_loss = F.cross_entropy(logits_flattened, targets_flattened, reduction="sum")
    return total_loss / max(targets.numel(), 1)  # Prevent NaN when masking everything out
