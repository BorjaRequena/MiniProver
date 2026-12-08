"""Decoder-only transformer: pre-norm blocks of GQA attention and a SwiGLU MLP.

tokens -> embed -> [x + attn(norm(x)); x + mlp(norm(x))] x n_layers -> norm -> lm_head
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from .config import ModelConfig
from .layers import CausalSelfAttention, KVCache, RMSNorm, RoPE, SwiGLU, padded_causal_mask


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, rope: RoPE) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attn = CausalSelfAttention(
            config.d_model, config.n_heads, rope, n_kv_heads=config.n_kv_heads
        )
        self.mlp_norm = RMSNorm(config.d_model, config.norm_eps)
        self.mlp = SwiGLU(config.d_model, config.ffn_hidden_dim)

    def forward(
        self,
        x: Tensor,
        positions: Tensor | None = None,
        kv_cache: KVCache | None = None,
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        """Apply one pre-norm block: attention, then the MLP, each added to the residual stream.

        Args:
            x (Tensor): The residual stream with shape (batch_size, seq_len, d_model)
            positions (Tensor, optional): The position of each element in the sequence
                with shape (batch_size, seq_len) or (seq_len,)
            kv_cache (KVCache, optional): This block's key-value cache from previous steps
            attn_mask (Tensor, optional): The attention mask with shape (batch_size, 1, q_len, kv_len)
        Returns:
            Tensor: The updated residual stream with shape (batch_size, seq_len, d_model)
        """
        x = x + self.attn(self.attn_norm(x), positions, kv_cache, attn_mask)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        rope = RoPE(config.rope_base)  # parameter-free, shared by every block
        self.blocks = nn.ModuleList(TransformerBlock(config, rope) for _ in range(config.n_layers))
        self.norm = RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """N(0, init_std) for every matrix, RMSNorm gains at 1 (set by RMSNorm itself).

        The two projections that write into the residual stream (attention's w_o and
        the MLP's w_down) get std / sqrt(2 · n_layers): the stream is a sum of
        2 · n_layers such writes, so this keeps its variance at init independent of depth.
        """
        std = self.config.init_std
        for module in self.modules():
            if isinstance(module, nn.Linear | nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
        residual_std = std / math.sqrt(2 * self.config.n_layers)
        for block in self.blocks:
            assert isinstance(block, TransformerBlock)
            nn.init.normal_(block.attn.w_o.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=residual_std)

    def new_kv_caches(
        self, batch_size: int, *, dtype: torch.dtype, device: torch.device
    ) -> list[KVCache]:
        """One empty cache per block, sized for max_seq_len."""
        c = self.config
        return [
            KVCache(batch_size, c.n_kv_heads, c.max_seq_len, c.d_head, dtype=dtype, device=device)
            for _ in range(c.n_layers)
        ]

    def forward(
        self,
        tokens: Tensor,
        kv_caches: list[KVCache] | None = None,
        pad_lengths: Tensor | None = None,
    ) -> Tensor:
        """Map token ids to next-token logits.

        With kv_caches, `tokens` are only the new tokens and their positions
        continue after what the caches already hold.

        Args:
            tokens (Tensor): The token ids with shape (batch_size, seq_len)
            kv_caches (list[KVCache], optional): One cache per block, filled in place
            pad_lengths (Tensor, optional): The number of left padding tokens for each sequence
                with shape (batch_size,)
        Returns:
            Tensor: The logits with shape (batch_size, seq_len, vocab_size)
        Raises:
            ValueError: If the cached plus new tokens exceed max_seq_len
        """
        start = 0 if kv_caches is None else kv_caches[0].length
        end = start + tokens.shape[1]
        if end > self.config.max_seq_len:
            raise ValueError(f"Maximum sequence length exceeded: {end} > {self.config.max_seq_len}")
        positions = torch.arange(start, end, device=tokens.device)
        attn_mask = (
            None
            if pad_lengths is None
            else padded_causal_mask(start, end, pad_lengths, device=tokens.device)
        )

        x = self.embed(tokens)

        caches: Sequence[KVCache | None] = (
            [None] * len(self.blocks) if kv_caches is None else kv_caches
        )
        for tfm_block, kv_cache in zip(self.blocks, caches, strict=True):
            x = tfm_block(x, positions, kv_cache, attn_mask)
        x = self.norm(x)
        return self.lm_head(x)
