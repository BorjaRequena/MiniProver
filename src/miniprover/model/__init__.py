"""Decoder-only transformer. Imports only torch; knows nothing about tasks or tokenizers."""

from .config import ModelConfig

__all__ = ["ModelConfig"]
