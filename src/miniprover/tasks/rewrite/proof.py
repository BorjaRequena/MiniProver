"""Theorems, proof steps, and the textual proof format.

The format is shared by the generator (which prints proofs) and the verifier
(which parses them), so it is defined once, here:

    prove: <lhs> = <rhs>          the statement (the prompt)
    <lhs>                         a proof starts from the lhs,
    = <expr> by <rule>            makes one rewrite per line,
    qed                           and ends with qed
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .expr import Expr, to_str

QED = "qed"
STEP_PATTERN = re.compile(r"=\s*(?P<expr>.+?)\s+by\s+(?P<rule>\w+)")


@dataclass(frozen=True)
class Step:
    expr: Expr  # the expression after the rewrite
    rule: str


@dataclass(frozen=True)
class Theorem:
    lhs: Expr
    rhs: Expr
    proof: tuple[Step, ...]  # one reference proof; the verifier accepts any valid proof

    def __post_init__(self) -> None:
        if not self.proof or self.proof[-1].expr != self.rhs:
            raise ValueError("reference proof must be non-empty and end at rhs")


def format_statement(lhs: Expr, rhs: Expr) -> str:
    return f"prove: {to_str(lhs)} = {to_str(rhs)}"


def format_step(step: Step) -> str:
    return f"= {to_str(step.expr)} by {step.rule}"


def format_chain(start: Expr, steps: Sequence[Step]) -> str:
    """A rewrite chain without the closing qed (the pre-training format)."""
    return "\n".join([to_str(start), *map(format_step, steps)])


def format_proof(start: Expr, steps: Sequence[Step]) -> str:
    return f"{format_chain(start, steps)}\n{QED}"
