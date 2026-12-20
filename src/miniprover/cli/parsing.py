"""Argument types: parse a string from the shell into a typed value."""

from __future__ import annotations

UNITS = {"K": 10**3, "M": 10**6, "G": 10**9}


def parse_count(text: str) -> int:
    """'200M' -> 200_000_000. Also accepts K, G and plain integers."""
    normalized = text.strip().upper()
    try:
        if normalized and normalized[-1] in UNITS:
            return int(float(normalized[:-1]) * UNITS[normalized[-1]])
        return int(normalized)
    except ValueError:
        raise ValueError(f"not a count: {text!r} (expected e.g. 40M, 1.5K or 1000)") from None


def parse_ks(text: str) -> tuple[int, ...]:
    """'1,4,8,16' -> (1, 4, 8, 16). Rejects empty or non-positive entries."""
    parts = [part.strip() for part in text.split(",")]
    if not text.strip() or any(not part for part in parts):
        raise ValueError(f"expected comma-separated positive integers, got {text!r}")
    try:
        values = tuple(int(part) for part in parts)
    except ValueError:
        raise ValueError(f"expected comma-separated positive integers, got {text!r}") from None
    if any(k < 1 for k in values):
        raise ValueError(f"every k must be at least 1, got {list(values)}")
    return values
