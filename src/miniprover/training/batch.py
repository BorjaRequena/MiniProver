"""Random fixed-length windows from a packed token shard.

A shard is one flat stream of whole documents, each framed as BOS ... EOS (see
`data.build`). A training row is a contiguous slice of that stream, not one padded
document: slices may cross document boundaries, and BOS and EOS are ordinary
targets the model learns to predict.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor


@dataclass(frozen=True)
class Batch:
    """Token ids the model reads, and the token that should follow each one.

    inputs[:, t] is trained to predict targets[:, t]. Both are CPU torch.long
    tensors with shape (batch_size, seq_len).
    """

    inputs: Tensor
    targets: Tensor


def sample_batch(
    tokens: npt.NDArray[np.uint8],
    *,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
) -> Batch:
    """Cut `batch_size` random windows of seq_len + 1 tokens out of a shard.

    Each window splits into inputs (its first seq_len tokens) and targets (its last
    seq_len tokens), so targets are the inputs shifted left by one. Every start index
    whose window fits in the shard is equally likely, including both ends.

    Args:
        tokens (np.ndarray): The shard, a 1-D uint8 array, possibly a read-only memory map
        batch_size (int): The number of windows, sampled independently
        seq_len (int): The number of input tokens per window
        rng (np.random.Generator): Random number generator, advanced by each call
    Returns:
        Batch: Writable copies with shape (batch_size, seq_len): editing them leaves
            the shard unchanged
    Raises:
        ValueError: If tokens is not 1-D, batch_size or seq_len is less than 1, or the
            shard is shorter than seq_len + 1.
    """
    if tokens.ndim != 1:
        raise ValueError(f"tokens must be 1-D, got {tokens.ndim}-D.")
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
    return Batch(inputs, targets)
