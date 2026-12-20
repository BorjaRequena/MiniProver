"""The proof checker: the task's ground truth and the RL reward.

It accepts any valid proof, not just the reference one, and pins the first and
last lines to the statement so a model cannot "prove" an easier theorem (the
job SafeVerify does for Leanstral). It is total: any text gets a Verdict.
"""

from __future__ import annotations

from dataclasses import dataclass

from .expr import Expr, parse
from .proof import QED, STEP_PATTERN
from .rules import RULES, rewrites

MAX_STEPS = 64


@dataclass(frozen=True)
class Verdict:
    ok: bool
    message: str
    line: int | None = None  # 1-based line of the first error, for feedback

    @property
    def reason(self) -> str:
        """Error message without any leading 'line N: ' prefix, for aggregation."""
        if self.line is not None:
            return self.message.removeprefix(f"line {self.line}: ")
        return self.message


def check_proof(text: str, lhs: Expr, rhs: Expr, max_steps: int = MAX_STEPS) -> Verdict:
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines or lines[-1] != QED:
        return Verdict(False, f"proof must end with '{QED}'")
    lines = lines[:-1]
    if not lines:
        return Verdict(False, "empty proof")
    if len(lines) > max_steps + 1:
        return Verdict(False, f"proof longer than {max_steps} steps")

    try:
        current = parse(lines[0])
    except ValueError as err:
        return _error(1, str(err))
    if current != lhs:
        return _error(1, "does not start from the theorem's left-hand side")

    for number, line in enumerate(lines[1:], start=2):
        m = STEP_PATTERN.fullmatch(line)
        if m is None:
            return _error(number, "expected '= <expr> by <rule>'")
        rule = RULES.get(m["rule"])
        if rule is None:
            return _error(number, f"unknown rule '{m['rule']}'")
        try:
            nxt = parse(m["expr"])
        except ValueError as err:
            return _error(number, str(err))
        if nxt not in rewrites(current, rule):
            return _error(number, f"not a single application of {rule.name}")
        current = nxt

    if current != rhs:
        return _error(len(lines), "does not end at the theorem's right-hand side")
    return Verdict(True, "ok")


def _error(line: int, message: str) -> Verdict:
    return Verdict(False, f"line {line}: {message}", line)
