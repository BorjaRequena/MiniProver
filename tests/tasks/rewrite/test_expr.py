import re

import pytest

from miniprover.tasks.rewrite.expr import MAX_DEPTH, evaluate, parse, size, to_str


class TestToStr:
    def test_leaf_prints_as_itself(self) -> None:
        assert to_str("a") == "a"

    def test_top_level_operation_is_not_parenthesized(self) -> None:
        assert to_str(("+", "a", "b")) == "a+b"

    def test_compound_children_are_parenthesized(self) -> None:
        assert to_str(("*", ("+", "a", "b"), "c")) == "(a+b)*c"


class TestParse:
    def test_builds_the_expression_tree(self) -> None:
        assert parse("(a+b)*c") == ("*", ("+", "a", "b"), "c")

    @pytest.mark.parametrize("text", ["a", "0", "a+b", "(a+b)*c", "a*(b+(c*d))", "((a+b)*1)+0"])
    def test_inverts_to_str(self, text: str) -> None:
        assert to_str(parse(text)) == text

    def test_ignores_spaces(self) -> None:
        assert parse(" a + ( b * c ) ") == parse("a+(b*c)")

    def test_accepts_redundant_parentheses(self) -> None:
        assert parse("((a))+b") == parse("a+b")

    @pytest.mark.parametrize(
        ("text", "reason"),
        [
            ("", "unexpected end"),
            ("a+", "unexpected end"),
            ("(a+b", "missing ')'"),
            ("a+b+c", "trailing characters"),  # chains need explicit parentheses
            ("x", "unexpected character 'x'"),  # only variables a-d
            ("X", "unexpected character 'X'"),  # pattern variables are not expressions
        ],
    )
    def test_rejects_malformed_text(self, text: str, reason: str) -> None:
        with pytest.raises(ValueError, match=re.escape(reason)):
            parse(text)

    def test_accepts_nesting_up_to_max_depth(self) -> None:
        assert parse("(" * MAX_DEPTH + "a" + ")" * MAX_DEPTH) == "a"

    def test_rejects_nesting_beyond_max_depth(self) -> None:
        # a ValueError like any other malformed input, not a RecursionError
        with pytest.raises(ValueError, match="nested deeper than"):
            parse("(" * (MAX_DEPTH + 1) + "a" + ")" * (MAX_DEPTH + 1))


class TestSize:
    @pytest.mark.parametrize(("text", "expected"), [("a", 1), ("a+b", 3), ("(a+b)*c", 5)])
    def test_counts_nodes(self, text: str, expected: int) -> None:
        assert size(parse(text)) == expected


class TestEvaluate:
    def test_variables_take_their_value_from_the_environment(self) -> None:
        assert evaluate(parse("a*(b+1)"), {"a": 2, "b": 3}) == 8

    def test_constants_need_no_environment(self) -> None:
        assert evaluate(parse("(1+1)*0"), {}) == 0
