"""Multi-head causal self-attention layer."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .kv_cache import KVCache
from .rope import RoPE


class CausalSelfAttention(nn.Module):
    """Causal self-attention layer."""

    def __init__(
        self, d_model: int, n_heads: int, rope: RoPE, n_kv_heads: int | None = None
    ) -> None:
        super().__init__()
        self.rope = rope
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        self.d_head = d_model // n_heads
        d_kv = self.d_head * self.n_kv_heads

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_kv, bias=False)
        self.w_v = nn.Linear(d_model, d_kv, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self, x: Tensor, positions: Tensor | None = None, kv_cache: KVCache | None = None
    ) -> Tensor:
        """Apply the causal self-attention mechanism.

        Args:
            x (Tensor): The input tensor with shape (batch_size, seq_len, d_model)
            positions (Tensor, optional): The position of each element in the sequence
                with shape (batch_size, seq_len) or (seq_len,)
            kv_cache (KVCache, optional): The key-value cache from previous steps
        Returns:
            Tensor: The output tensor with shape (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, _ = x.shape
        start = 0 if kv_cache is None else kv_cache.length
        if positions is None:
            positions = torch.arange(start, start + seq_len, device=x.device)

        q = self.w_q(x)  # (batch_size, seq_len, d_model)
        k = self.w_k(x)
        v = self.w_v(x)

        q = q.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_kv_heads, self.d_head).transpose(1, 2)

        q = self.rope(q, positions)
        k = self.rope(k, positions)

        if kv_cache is not None:
            k, v = kv_cache.update(k, v)

        q_len, k_len = q.shape[2], k.shape[2]
        if q_len == k_len:
            # Same length of keys and queries: either no cache or cache is empty
            values = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        elif q_len == 1:
            # One new token: it is the last position, so it sees every key.
            # No mask for fast FlashAttention SDPA kernels
            values = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        else:
            # Several new tokens on top of a non-empty cache: bottom-right aligned mask
            mask = torch.tril(
                torch.ones(q_len, k_len, device=q.device, dtype=torch.bool), diagonal=k_len - q_len
            )
            values = F.scaled_dot_product_attention(q, k, v, enable_gqa=True, attn_mask=mask)

        values = values.transpose(1, 2).flatten(-2)
        return self.w_o(values)
