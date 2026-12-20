"""Random fixed-length windows from a packed token shard.

A shard is one flat stream of whole documents, each framed as BOS ... EOS (see
`data.build`). A training row is a contiguous slice of that stream, not one padded
document: slices may cross document boundaries, and BOS and EOS are ordinary
targets the model learns to predict.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor


@dataclass(frozen=True)
class Batch:
    """Token ids the model reads, and the token that should follow each one.

    inputs[:, t] is trained to predict targets[:, t]. Both are CPU torch.long
    tensors with shape (batch_size, seq_len). `loss_mask`, when present, is a
    CPU torch.bool tensor of the same shape aligned with `targets`.
    """

    inputs: Tensor
    targets: Tensor
    loss_mask: Tensor | None = None

    def to(self, device: torch.device | str) -> Batch:
        return Batch(
            inputs=self.inputs.to(device),
            targets=self.targets.to(device),
            loss_mask=None if self.loss_mask is None else self.loss_mask.to(device),
        )


def sample_batch(
    tokens: npt.NDArray[np.uint8],
    *,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    mask: npt.NDArray[np.uint8] | None = None,
) -> Batch:
    """Cut `batch_size` random windows of seq_len + 1 tokens out of a shard.

    Each window splits into inputs (its first seq_len tokens) and targets (its last
    seq_len tokens), so targets are the inputs shifted left by one. Every start index
    whose window fits in the shard is equally likely, including both ends. When
    `mask` is given, its slice is shifted together with `targets`.

    Args:
        tokens (np.ndarray): The shard, a 1-D uint8 array, possibly a read-only memory map
        batch_size (int): The number of windows, sampled independently
        seq_len (int): The number of input tokens per window
        rng (np.random.Generator): Random number generator, advanced by each call
        mask (np.ndarray, optional): Per-token 0/1 mask with the same shape as `tokens`
    Returns:
        Batch: Writable copies with shape (batch_size, seq_len): editing them leaves
            the shard unchanged
    Raises:
        ValueError: If tokens is not 1-D, mask shape does not match tokens, batch_size
            or seq_len is less than 1, or the shard is shorter than seq_len + 1.
    """
    if tokens.ndim != 1:
        raise ValueError(f"tokens must be 1-D, got {tokens.ndim}-D.")
    if mask is not None and mask.shape != tokens.shape:
        raise ValueError(f"mask shape {mask.shape} does not match tokens shape {tokens.shape}")
    if len(tokens) < seq_len + 1:
        raise ValueError(
            f"Shard of length {len(tokens)} should be at least seq_len + 1, got seq_len={seq_len}."
        )
    if batch_size < 1 or seq_len < 1:
        raise ValueError(
            f"batch_size and seq_len must be at least 1, got batch_size={batch_size} and seq_len={seq_len}."
        )

    starts = rng.integers(0, len(tokens) - seq_len, size=batch_size)
    indices = starts[:, None] + np.arange(seq_len + 1)
    window = tokens[indices]
    inputs = torch.tensor(window[:, :-1], dtype=torch.long)
    targets = torch.tensor(window[:, 1:], dtype=torch.long)
    loss_mask = None if mask is None else torch.tensor(mask[indices][:, 1:], dtype=torch.bool)
    return Batch(inputs, targets, loss_mask)


def sample_mixture(
    shards: Sequence[npt.NDArray[np.uint8]],
    weights: Sequence[float],
    *,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    masks: Sequence[npt.NDArray[np.uint8] | None] | None = None,
) -> Batch:
    """Sample a batch whose rows come from a weighted mixture of shards.

    A one-shard mixture is exactly `sample_batch`, including RNG consumption, so
    a resumed pre-training run stays bit-exact. With several shards, each row
    independently draws a shard in proportion to `weights`, then a window from
    that shard. If any shard carries a mask, unmasked shards contribute all-True
    rows so the batch has one rectangular `loss_mask`.
    """
    if len(shards) != len(weights):
        raise ValueError(
            f"shards and weights must have the same length, got {len(shards)} and {len(weights)}"
        )
    if masks is not None and len(masks) != len(shards):
        raise ValueError(
            f"masks and shards must have the same length, got {len(masks)} and {len(shards)}"
        )
    if not shards:
        raise ValueError("mixture must contain at least one shard")
    if any(weight <= 0 for weight in weights):
        raise ValueError("every mixture weight must be positive")
    if batch_size < 1 or seq_len < 1:
        raise ValueError(
            f"batch_size and seq_len must be at least 1, got batch_size={batch_size} and seq_len={seq_len}."
        )
    shard_masks: Sequence[npt.NDArray[np.uint8] | None] = (
        [None] * len(shards) if masks is None else masks
    )
    if len(shards) == 1:
        return sample_batch(
            shards[0], batch_size=batch_size, seq_len=seq_len, rng=rng, mask=shard_masks[0]
        )

    probabilities = np.asarray(weights, dtype=np.float64)
    probabilities /= probabilities.sum()
    chosen = rng.choice(len(shards), size=batch_size, p=probabilities)
    rows = [
        sample_batch(
            shards[int(index)],
            batch_size=1,
            seq_len=seq_len,
            rng=rng,
            mask=shard_masks[int(index)],
        )
        for index in chosen
    ]
    has_mask = any(row.loss_mask is not None for row in rows)
    loss_mask = (
        torch.cat(
            [
                row.loss_mask
                if row.loss_mask is not None
                else torch.ones_like(row.targets, dtype=torch.bool)
                for row in rows
            ]
        )
        if has_mask
        else None
    )
    return Batch(
        inputs=torch.cat([row.inputs for row in rows]),
        targets=torch.cat([row.targets for row in rows]),
        loss_mask=loss_mask,
    )
