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
