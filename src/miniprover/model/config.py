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
    max_seq_len: int = 512
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError(f"d_model={self.d_model} is not divisible by n_heads={self.n_heads}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads
