"""Decoder-only transformer. Imports only torch; knows nothing about tasks or tokenizers."""

from .config import ModelConfig
from .transformer import Transformer, TransformerBlock

__all__ = ["ModelConfig", "Transformer", "TransformerBlock"]
