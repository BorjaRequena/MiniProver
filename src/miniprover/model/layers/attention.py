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
        self,
        x: Tensor,
        positions: Tensor | None = None,
        kv_cache: KVCache | None = None,
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        """Apply the causal self-attention mechanism.

        Args:
            x (Tensor): The input tensor with shape (batch_size, seq_len, d_model)
            positions (Tensor, optional): The position of each element in the sequence
                with shape (batch_size, seq_len) or (seq_len,)
            kv_cache (KVCache, optional): The key-value cache from previous steps
            attn_mask (Tensor, optional): The attention mask with shape (batch_size, 1, q_len, kv_len)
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
        if attn_mask is not None:
            # Custom attention mask, we just pass it forward
            values = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, enable_gqa=True)
        elif q_len == 1:
            # Single decoding step with one new token
            # We don't use mask since it can see all the previous tokens for a fast SDPA kernel
            values = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        elif q_len == k_len:
            # Square attention matrix, we use the causal mask for fast FlashAttention kernels
            values = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            # Several new tokens on top of a non-empty cache: bottom-right aligned mask
            attn_mask = padded_causal_mask(k_len - q_len, k_len, device=q.device)
            values = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, enable_gqa=True)

        values = values.transpose(1, 2).flatten(-2)
        return self.w_o(values)


def padded_causal_mask(
    start: int, end: int, pad_lengths: Tensor | None = None, *, device: torch.device
) -> Tensor:
    """Create a causal attention mask with queries that go from positions [start, end) and
    keys that go from positions [0, end), thus generating a bottom-right aligned mask.

    The padding is assumed to be on the left of the sequence.

    Args:
        start (int): The position of the first new input token
        end (int): The position of the last new input token + 1 (length of the sequence)
        pad_lengths (Tensor, optional): The number of left padding tokens for each sequence
            with shape (batch_size,)
        device (torch.device): The device to create the mask on
    Returns:
        Tensor: The boolean attention mask broadcastable to (batch_size, n_heads, q_len, kv_len)
            with shape (end-start, end) or (batch_size, 1, end-start, end), with
            q_len = end-start and kv_len = end
    """
    query_idx = torch.arange(start, end, device=device)
    key_idx = torch.arange(end, device=device)

    causal_mask = key_idx[None, :] <= query_idx[:, None]  # (q_len, kv_len)

    if pad_lengths is None:
        return causal_mask

    padding_mask = key_idx[None, :] >= pad_lengths[:, None]  # (batch_size, kv_len)

    padded_causal_mask = causal_mask.unsqueeze(0) & padding_mask.unsqueeze(-2)
    return padded_causal_mask.unsqueeze(1)
