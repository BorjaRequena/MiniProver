import pytest

from miniprover.tasks.rewrite.expr import evaluate, parse, to_str
from miniprover.tasks.rewrite.rules import RULES, rewrites


def rewrite(text: str, rule: str, *, for_walks: bool = False) -> set[str]:
    """All one-step rewrites of `text` by `rule`, as strings."""
    return {to_str(e) for e in rewrites(parse(text), RULES[rule], for_walks=for_walks)}


class TestRewrites:
    def test_rewrites_lhs_to_rhs(self) -> None:
        assert rewrite("a*(b+c)", "distrib") == {"(a*b)+(a*c)"}

    def test_rewrites_rhs_to_lhs(self) -> None:
        assert rewrite("(a*b)+(a*c)", "distrib") == {"a*(b+c)"}

    def test_applies_at_every_position(self) -> None:
        assert rewrite("(a+b)+c", "add_comm") == {"c+(a+b)", "(b+a)+c"}

    def test_is_empty_when_the_rule_does_not_apply(self) -> None:
        assert rewrite("a*b", "add_comm") == set()

    def test_never_returns_the_input(self) -> None:
        assert rewrite("a+a", "add_comm") == set()

    def test_repeated_pattern_variable_must_bind_the_same_subexpression(self) -> None:
        # rhs of distrib is X*Y + X*Z: both products need the same left factor
        assert rewrite("(a*b)+(c*d)", "distrib") == set()


class TestDirections:
    def test_rule_that_forgets_a_variable_only_applies_forward(self) -> None:
        # x*0 -> 0 is fine, but 0 -> x*0 cannot know what x is
        assert not RULES["mul_zero"].reversible
        assert rewrite("a*0", "mul_zero") == {"0"}
        assert rewrite("0", "mul_zero") == set()

    @pytest.mark.parametrize(("rule", "grown"), [("add_zero", "a+0"), ("mul_one", "a*1")])
    def test_identity_rules_grow_terms_in_proofs_but_not_in_walks(
        self, rule: str, grown: str
    ) -> None:
        assert rewrite("a", rule) == {grown}
        assert rewrite("a", rule, for_walks=True) == set()


class TestSoundness:
    """Rules are identities, so a rewrite never changes an expression's value.

    The generator and the verifier are both built on `rewrites`, so "generated
    proofs verify" cannot catch a wrong rule. This checks against `evaluate`.
    """

    EXPRESSIONS = (
        "a*(b+c)",
        "(a*b)+(a*c)",
        "(a+b)+c",
        "a+(b+c)",
        "(a*b)*c",
        "a*(b*c)",
        "(a+0)*(b*1)",
        "(a*0)+d",
    )
    ENVIRONMENTS = ({"a": 2, "b": 3, "c": 5, "d": 7}, {"a": -1, "b": 0, "c": 4, "d": -3})

    @pytest.mark.parametrize("rule", RULES)
    def test_rewrites_preserve_value(self, rule: str) -> None:
        pairs = [
            (parse(text), result)
            for text in self.EXPRESSIONS
            for result in rewrites(parse(text), RULES[rule])
        ]
        assert pairs, f"no expression exercises {rule}"
        for before, after in pairs:
            for env in self.ENVIRONMENTS:
                change = f"{to_str(before)} -> {to_str(after)}"
                assert evaluate(after, env) == evaluate(before, env), change
