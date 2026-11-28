"""Character-level tokenizer with a few special tokens."""

from __future__ import annotations

import re
from collections.abc import Iterable

PAD = "<|pad|>"
BOS = "<|bos|>"
EOS = "<|eos|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"
SPECIAL_TOKENS = (PAD, BOS, EOS, USER, ASSISTANT)
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789+*()=:_ \n"


class CharTokenizer:
    """One id per special token, one id per character. With fewer than 256 ids,
    token streams fit in uint8 arrays."""

    def __init__(self, chars: str = CHARS, special_tokens: tuple[str, ...] = SPECIAL_TOKENS):
        self.int_to_str: list[str] = [*special_tokens, *chars]
        self.stoi: dict[str, int] = {s: i for i, s in enumerate(self.int_to_str)}
        self._specials = frozenset(special_tokens)
        self._splitter = re.compile("(" + "|".join(map(re.escape, special_tokens)) + ")")

    @property
    def vocab_size(self) -> int:
        return len(self.int_to_str)

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS]

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for part in self._splitter.split(text):
            if part in self._specials:
                ids.append(self.stoi[part])
                continue
            for ch in part:
                if ch not in self.stoi:
                    raise ValueError(f"character {ch!r} is not in the vocabulary")
                ids.append(self.stoi[ch])
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.int_to_str[i] for i in ids)
