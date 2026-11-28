"""Expressions: the data model of the rewrite task.

An expression is a leaf (a one-character variable or constant) or a binary node
`(op, left, right)`. Plain tuples keep expressions immutable, hashable and cheap
to compare; the `Expr` alias documents the shape for the type checker.
"""

from __future__ import annotations

from collections.abc import Mapping

type Expr = str | tuple[str, Expr, Expr]

VARIABLES = ("a", "b", "c", "d")
CONSTANTS = ("0", "1")
OPERATORS = ("+", "*")
# parse() recurses once per "(", so model output must not choose the depth. 64 is
# far above any generated expression and far below Python's recursion limit.
MAX_DEPTH = 64


def to_str(e: Expr) -> str:
    """Canonical printer. Every compound child is parenthesized, so each
    expression has exactly one spelling and `parse(to_str(e)) == e`."""
    if isinstance(e, str):
        return e
    op, left, right = e
    return f"{_wrap(left)}{op}{_wrap(right)}"


def _wrap(e: Expr) -> str:
    return e if isinstance(e, str) else f"({to_str(e)})"


def parse(text: str) -> Expr:
    """Inverse of `to_str` (spaces are ignored). Raises ValueError on any bad
    input, including parentheses nested deeper than MAX_DEPTH."""
    s = text.replace(" ", "")
    pos = 0
    depth = 0

    def atom() -> Expr:
        nonlocal pos, depth
        if pos >= len(s):
            raise ValueError("unexpected end of expression")
        ch = s[pos]
        if ch == "(":
            depth += 1
            if depth > MAX_DEPTH:
                raise ValueError(f"parentheses nested deeper than {MAX_DEPTH}")
            pos += 1
            e = expr()
            if pos >= len(s) or s[pos] != ")":
                raise ValueError("missing ')'")
            pos += 1
            depth -= 1
            return e
        if ch in VARIABLES or ch in CONSTANTS:
            pos += 1
            return ch
        raise ValueError(f"unexpected character {ch!r}")

    def expr() -> Expr:
        nonlocal pos
        left = atom()
        if pos < len(s) and s[pos] in OPERATORS:
            op = s[pos]
            pos += 1
            return (op, left, atom())
        return left

    e = expr()
    if pos != len(s):
        raise ValueError("trailing characters")
    return e


def size(e: Expr) -> int:
    """Number of nodes."""
    if isinstance(e, str):
        return 1
    _, left, right = e
    return 1 + size(left) + size(right)


def evaluate(e: Expr, env: Mapping[str, int]) -> int:
    """Integer value of `e` with variables assigned by `env`.

    This is the task's semantics, independent of the rewriting engine. Every
    rewrite must preserve it, which is how the tests check the engine (and,
    later, how a counterexample will disprove a false identity).
    """
    if isinstance(e, str):
        return int(e) if e in CONSTANTS else env[e]
    op, left, right = e
    a, b = evaluate(left, env), evaluate(right, env)
    return a + b if op == "+" else a * b
