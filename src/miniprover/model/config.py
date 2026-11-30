"""Model hyperparameters. Saved with every checkpoint, so a model can be rebuilt
from its checkpoint alone. Fields are added as components are implemented."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int  # set by the training code from the tokenizer; model/ never imports it
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    n_kv_heads: int = 2  # GQA: groups of n_heads // n_kv_heads query heads share a K/V head
    max_seq_len: int = 512
    norm_eps: float = 1e-5
    ffn_multiple_of: int = 64
    rope_base: float = 10000.0
    tie_embeddings: bool = True  # lm_head reuses the embedding matrix
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError(f"d_model={self.d_model} is not divisible by n_heads={self.n_heads}")
        if self.n_kv_heads < 1 or self.n_heads % self.n_kv_heads:
            raise ValueError(
                f"n_heads={self.n_heads} must be a multiple of n_kv_heads={self.n_kv_heads}"
            )
        if self.d_head % 2:
            raise ValueError(
                f"RoPE rotates pairs of dimensions, so d_head={self.d_head} must be even"
            )
        if self.ffn_multiple_of < 1:
            raise ValueError(f"ffn_multiple_of must be positive, got {self.ffn_multiple_of}")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def ffn_hidden_dim(self) -> int:
        """SwiGLU hidden size: 8/3·d_model keeps 3 matrices at the parameter count
        of a 4·d_model two-matrix MLP. Rounded up for hardware-friendly shapes."""
        ffn_hidden_dim = 8 * self.d_model // 3
        multiple_of = self.ffn_multiple_of
        return (ffn_hidden_dim + multiple_of - 1) // multiple_of * multiple_of
