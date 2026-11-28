import pytest

from miniprover.tasks.rewrite.expr import parse
from miniprover.tasks.rewrite.proof import (
    Step,
    Theorem,
    format_chain,
    format_proof,
    format_statement,
)

START = parse("a*(b+c)")
STEPS = (Step(parse("(a*b)+(a*c)"), "distrib"), Step(parse("(a*c)+(a*b)"), "add_comm"))


class TestTheorem:
    def test_holds_a_proof_that_ends_at_rhs(self) -> None:
        theorem = Theorem(START, STEPS[-1].expr, STEPS)
        assert theorem.proof == STEPS

    def test_rejects_an_empty_proof(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            Theorem(START, START, ())

    def test_rejects_a_proof_that_ends_elsewhere(self) -> None:
        with pytest.raises(ValueError, match="end at rhs"):
            Theorem(START, parse("a"), STEPS)


class TestFormat:
    def test_statement(self) -> None:
        assert format_statement(START, STEPS[-1].expr) == "prove: a*(b+c) = (a*c)+(a*b)"

    def test_proof_is_start_then_one_step_per_line_then_qed(self) -> None:
        assert format_proof(START, STEPS) == (
            "a*(b+c)\n= (a*b)+(a*c) by distrib\n= (a*c)+(a*b) by add_comm\nqed"
        )

    def test_chain_is_a_proof_without_qed(self) -> None:
        assert format_chain(START, STEPS) == format_proof(START, STEPS).removesuffix("\nqed")
