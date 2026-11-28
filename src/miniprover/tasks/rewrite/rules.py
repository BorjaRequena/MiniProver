"""Rewrite rules and the one-step rewriting engine.

A rule is data: two patterns over the pattern variables X, Y, Z, such as
`X*(Y+Z) = X*Y + X*Z`. `rewrites` is the single primitive that both the
generator (to propose moves) and the verifier (to check moves) are built on.
Because they share it, a bug here would be invisible to "generated proofs
verify"; tests/tasks/rewrite/test_rules.py checks it against `evaluate` instead.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .expr import Expr

PATTERN_VARS = ("X", "Y", "Z")  # uppercase never appears in expressions
type Bindings = dict[str, Expr]


@dataclass(frozen=True)
class Rule:
    name: str
    lhs: Expr
    rhs: Expr
    # Whether random walks may apply rhs -> lhs. Off for x+0 = x and x*1 = x:
    # their reverse (x -> x+0) applies at every position and would flood walks.
    # Proofs may still use the reverse direction.
    reverse_in_walks: bool = True

    @property
    def reversible(self) -> bool:
        """rhs -> lhs is well defined only if it introduces no unbound variable
        (for x*0 = 0, the reverse 0 -> x*0 cannot know what x is)."""
        return pattern_vars(self.lhs) <= pattern_vars(self.rhs)


RULES: dict[str, Rule] = {
    rule.name: rule
    for rule in (
        Rule("add_comm", ("+", "X", "Y"), ("+", "Y", "X")),
        Rule("mul_comm", ("*", "X", "Y"), ("*", "Y", "X")),
        Rule("add_assoc", ("+", ("+", "X", "Y"), "Z"), ("+", "X", ("+", "Y", "Z"))),
        Rule("mul_assoc", ("*", ("*", "X", "Y"), "Z"), ("*", "X", ("*", "Y", "Z"))),
        Rule("distrib", ("*", "X", ("+", "Y", "Z")), ("+", ("*", "X", "Y"), ("*", "X", "Z"))),
        Rule("add_zero", ("+", "X", "0"), "X", reverse_in_walks=False),
        Rule("mul_one", ("*", "X", "1"), "X", reverse_in_walks=False),
        Rule("mul_zero", ("*", "X", "0"), "0"),
    )
}


def pattern_vars(pattern: Expr) -> set[str]:
    if isinstance(pattern, str):
        return {pattern} if pattern in PATTERN_VARS else set()
    _, left, right = pattern
    return pattern_vars(left) | pattern_vars(right)


def match(pattern: Expr, e: Expr, bindings: Bindings | None = None) -> Bindings | None:
    """Bindings that make `pattern` equal to `e`, or None. A repeated variable
    must bind to the same subexpression (needed to factor x*y + x*z)."""
    bindings = {} if bindings is None else bindings
    if isinstance(pattern, str):
        if pattern in PATTERN_VARS:
            if pattern in bindings:
                return bindings if bindings[pattern] == e else None
            return {**bindings, pattern: e}
        return bindings if pattern == e else None
    if isinstance(e, str) or pattern[0] != e[0]:
        return None
    left = match(pattern[1], e[1], bindings)
    return None if left is None else match(pattern[2], e[2], left)


def substitute(pattern: Expr, bindings: Bindings) -> Expr:
    if isinstance(pattern, str):
        return bindings[pattern] if pattern in PATTERN_VARS else pattern
    op, left, right = pattern
    return (op, substitute(left, bindings), substitute(right, bindings))


def rewrites(e: Expr, rule: Rule, *, for_walks: bool = False) -> list[Expr]:
    """Every expression reachable from `e` by one application of `rule`, at any
    position, in either direction. Results always differ from `e`."""
    directions = [(rule.lhs, rule.rhs)]
    if rule.reversible and (rule.reverse_in_walks or not for_walks):
        directions.append((rule.rhs, rule.lhs))
    results: list[Expr] = []

    def visit(sub: Expr, rebuild: Callable[[Expr], Expr]) -> None:
        for src, dst in directions:
            bindings = match(src, sub)
            if bindings is not None:
                results.append(rebuild(substitute(dst, bindings)))
        if not isinstance(sub, str):
            op, left, right = sub
            visit(left, lambda x: rebuild((op, x, right)))
            visit(right, lambda x: rebuild((op, left, x)))

    visit(e, lambda x: x)
    return [r for r in results if r != e]
