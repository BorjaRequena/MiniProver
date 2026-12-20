import pytest

from miniprover.tasks.rewrite.expr import parse
from miniprover.tasks.rewrite.verify import check_proof

# prove: a*(b+c) = (a*c)+(a*b)
LHS, RHS = parse("a*(b+c)"), parse("(a*c)+(a*b)")
PROOF = """\
a*(b+c)
= (a*b)+(a*c) by distrib
= (a*c)+(a*b) by add_comm
qed"""


class TestAcceptsValidProofs:
    def test_accepts_the_reference_proof(self) -> None:
        assert check_proof(PROOF, LHS, RHS).ok

    def test_accepts_any_valid_proof_not_only_the_reference(self) -> None:
        other = "a*(b+c)\n= a*(c+b) by add_comm\n= (a*c)+(a*b) by distrib\nqed"
        assert check_proof(other, LHS, RHS).ok

    def test_accepts_rules_used_right_to_left(self) -> None:
        assert check_proof("a\n= a+0 by add_zero\nqed", parse("a"), parse("a+0")).ok

    def test_tolerates_indentation_and_blank_lines(self) -> None:
        messy = "\n  " + PROOF.replace("\n", "\n\n  ") + "\n\n"
        assert check_proof(messy, LHS, RHS).ok


class TestRejectsInvalidProofs:
    """Every rejection says why, and where when there is a line to point at."""

    @pytest.mark.parametrize(
        ("text", "message", "line"),
        [
            pytest.param(PROOF.removesuffix("\nqed"), "must end with 'qed'", None, id="no-qed"),
            pytest.param("qed", "empty proof", None, id="only-qed"),
            pytest.param(
                "a*(c+b)\n= (a*c)+(a*b) by distrib\nqed",
                "does not start from the theorem's left-hand side",
                1,
                id="proves-another-theorem",
            ),
            pytest.param(
                f"prove: a*(b+c) = (a*c)+(a*b)\n{PROOF}",
                "unexpected character 'p'",
                1,
                id="echoes-the-statement",
            ),
            pytest.param(
                "a*(b+c)\n= (a*b)+(a*c) by distrib\nqed",
                "does not end at the theorem's right-hand side",
                2,
                id="stops-early",
            ),
            pytest.param(
                "a*(b+c)\n= (a*c)+(a*b) by distrib\nqed",
                "not a single application of distrib",
                2,
                id="skips-a-step",
            ),
            pytest.param(
                PROOF.replace("by distrib", "by add_comm"),
                "not a single application of add_comm",
                2,
                id="cites-the-wrong-rule",
            ),
            pytest.param(
                PROOF.replace("by distrib", "by magic"),
                "unknown rule 'magic'",
                2,
                id="unknown-rule",
            ),
            pytest.param(
                PROOF.replace("= (a*b)+(a*c) by", "(a*b)+(a*c) by"),
                "expected '= <expr> by <rule>'",
                2,
                id="malformed-step",
            ),
            pytest.param(
                PROOF.replace("(a*b)+(a*c)", "(a*b)+", 1),
                "unexpected end",
                2,
                id="unparseable-expression",
            ),
        ],
    )
    def test_rejects(self, text: str, message: str, line: int | None) -> None:
        verdict = check_proof(text, LHS, RHS)
        assert not verdict.ok
        assert message in verdict.message
        assert verdict.line == line
        assert not verdict.reason.startswith("line ")
        assert message in verdict.reason

    def test_rejects_proofs_longer_than_max_steps(self) -> None:
        verdict = check_proof(PROOF, LHS, RHS, max_steps=1)
        assert not verdict.ok
        assert "longer than 1 steps" in verdict.message


class TestIsTotal:
    """The verifier scores raw model samples during RL, so any text gets a verdict.

    Malformed text is a failed proof, never an exception: an exception here is a
    verifier bug, and the training loop should stop rather than score it as 0.
    """

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("", id="empty"),
            pytest.param("\n \n", id="blank"),
            pytest.param("qed\nqed", id="double-qed"),
            pytest.param(")(\n= by\nqed", id="garbage"),
            pytest.param("<|eos|><|pad|>\nqed", id="special-tokens"),
            pytest.param("a+" * 5_000 + "a\nqed", id="long-line"),
            pytest.param("(" * 5_000 + "a" + ")" * 5_000 + "\nqed", id="deep-nesting"),
        ],
    )
    def test_rejects_pathological_text_with_a_verdict(self, text: str) -> None:
        assert not check_proof(text, LHS, RHS).ok
