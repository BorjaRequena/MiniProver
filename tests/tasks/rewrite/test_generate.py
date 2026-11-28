import itertools
import random

from miniprover.tasks import Split
from miniprover.tasks.rewrite.expr import Expr, size
from miniprover.tasks.rewrite.generate import (
    erase_loops,
    random_expr,
    random_theorem,
    random_walk,
    split_of,
)
from miniprover.tasks.rewrite.proof import Step, Theorem, format_proof
from miniprover.tasks.rewrite.rules import RULES, rewrites
from miniprover.tasks.rewrite.verify import check_proof

SEEDS = range(50)


def walks(n_steps: int = 8, max_size: int = 15) -> list[tuple[Expr, list[Step]]]:
    """One seeded (start, steps) random walk per seed."""
    result = []
    for seed in SEEDS:
        rng = random.Random(seed)
        start = random_expr(rng, depth=3)
        result.append((start, random_walk(rng, start, n_steps, max_size)))
    return result


class TestRandomExpr:
    def test_depth_zero_is_a_leaf(self) -> None:
        assert isinstance(random_expr(random.Random(0), depth=0), str)

    def test_size_is_bounded_by_depth(self) -> None:
        for seed in SEEDS:
            assert size(random_expr(random.Random(seed), depth=3)) <= 2**4 - 1


class TestRandomWalk:
    def test_each_step_is_one_application_of_its_rule(self) -> None:
        for start, steps in walks():
            current = start
            for step in steps:
                assert step.expr in rewrites(current, RULES[step.rule])
                current = step.expr

    def test_respects_max_size(self) -> None:
        for _, steps in walks(max_size=9):
            assert all(size(step.expr) <= 9 for step in steps)

    def test_never_undoes_the_previous_step(self) -> None:
        # e.g. a+b -> b+a -> a+b by add_comm twice: the walk wastes a step
        for start, steps in walks():
            visited = [start, *(step.expr for step in steps)]
            for before, after in zip(visited, visited[2:], strict=False):
                assert after != before

    def test_stops_when_no_rule_applies(self) -> None:
        assert random_walk(random.Random(0), "a", n_steps=5) == []


class TestEraseLoops:
    # Single letters stand in for expressions: only revisits matter here.
    def test_keeps_a_walk_without_revisits(self) -> None:
        steps = [Step("b", "r"), Step("c", "r")]
        assert erase_loops("a", steps) == steps

    def test_cuts_a_loop_back_to_its_first_visit(self) -> None:
        b, c, d = Step("b", "r"), Step("c", "r"), Step("d", "r")
        assert erase_loops("a", [b, c, Step("b", "r"), d]) == [b, d]

    def test_a_walk_back_to_the_start_erases_everything(self) -> None:
        assert erase_loops("a", [Step("b", "r"), Step("a", "r")]) == []


class TestSplitOf:
    def test_holds_out_a_minority_of_statements(self) -> None:
        exprs = [random_expr(random.Random(seed), depth=3) for seed in range(400)]
        splits = [split_of(lhs, rhs) for lhs, rhs in itertools.pairwise(exprs)]
        assert 0.05 < splits.count("test") / len(splits) < 0.15

    def test_a_statement_and_its_reverse_share_a_split(self) -> None:
        # a proof of b = a is a proof of a = b read backwards
        exprs = [random_expr(random.Random(seed), depth=3) for seed in range(200)]
        for lhs, rhs in itertools.pairwise(exprs):
            assert split_of(lhs, rhs) == split_of(rhs, lhs)


class TestRandomTheorem:
    def theorems(self, split: Split = "train") -> list[Theorem]:
        return [random_theorem(random.Random(seed), split=split) for seed in SEEDS]

    def test_reference_proof_verifies(self) -> None:
        for th in self.theorems():
            assert check_proof(format_proof(th.lhs, th.proof), th.lhs, th.rhs).ok

    def test_sides_differ(self) -> None:
        assert all(th.lhs != th.rhs for th in self.theorems())

    def test_proof_length_is_bounded_by_max_steps(self) -> None:
        for seed in SEEDS:
            assert len(random_theorem(random.Random(seed), max_steps=3).proof) <= 3

    def test_lands_in_the_requested_split(self) -> None:
        for split in ("train", "test"):
            assert all(split_of(th.lhs, th.rhs) == split for th in self.theorems(split))
