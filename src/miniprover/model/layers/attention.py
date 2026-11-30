"""Multi-head causal self-attention layer."""

import torch.nn.functional as F
from torch import Tensor, nn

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

    def forward(self, x: Tensor, positions: Tensor | None = None) -> Tensor:
        """Apply the causal self-attention mechanism.

        Args:
            x (Tensor): The input tensor with shape (batch_size, seq_len, d_model)
            positions (Tensor, optional): The position of each element in the sequence
                with shape (batch_size, seq_len) or (seq_len,)
        Returns:
            Tensor: The output tensor with shape (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, _ = x.shape

        q = self.w_q(x)  # (batch_size, seq_len, d_model)
        k = self.w_k(x)
        v = self.w_v(x)

        q = q.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_kv_heads, self.d_head).transpose(1, 2)

        q = self.rope(q, positions)
        k = self.rope(k, positions)

        values = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        values = values.transpose(1, 2).flatten(-2)
        return self.w_o(values)
