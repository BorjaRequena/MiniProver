"""KV cache: keys and values of past tokens for one attention layer, so decoding
computes k and v only for new tokens."""

import torch
from torch import Tensor


class KVCache:
    """Preallocated (batch, n_kv_heads, max_seq_len, d_head) buffers written in place.

    Keys are stored already rotated by RoPE. Create it in the dtype k and v will have
    (the model's compute dtype): writes cast silently.
    """

    def __init__(
        self,
        batch_size: int,
        n_kv_heads: int,
        max_seq_len: int,
        d_head: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ) -> None:
        self.max_seq_len = max_seq_len
        device = torch.device("cpu") if device is None else device

        self.length = 0
        self.k = torch.zeros(
            batch_size, n_kv_heads, max_seq_len, d_head, dtype=dtype, device=device
        )
        self.v = torch.zeros(
            batch_size, n_kv_heads, max_seq_len, d_head, dtype=dtype, device=device
        )

    def update(self, k_new: Tensor, v_new: Tensor) -> tuple[Tensor, Tensor]:
        """Write (batch, n_kv_heads, T, d_head) new keys and values after the cached ones
        and return everything cached so far, (batch, n_kv_heads, length, d_head)."""
        start = self.length
        end = start + k_new.shape[2]
        if end > self.max_seq_len:
            raise ValueError(f"Cache overflow: {end} > {self.max_seq_len}")

        self.k[:, :, start:end] = k_new
        self.v[:, :, start:end] = v_new
        self.length = end

        return self.k[:, :, :end], self.v[:, :, :end]
