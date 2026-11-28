import random

from miniprover.tasks import Task
from miniprover.tasks.rewrite.expr import Expr, parse, size
from miniprover.tasks.rewrite.generate import split_of
from miniprover.tasks.rewrite.proof import STEP_PATTERN, Theorem
from miniprover.tasks.rewrite.task import RewriteTask
from miniprover.tasks.rewrite.verify import check_proof

SEEDS = range(50)


class TestTaskProtocol:
    def test_implements_task(self, task: RewriteTask) -> None:
        typed: Task[Theorem] = task  # checked statically by ty
        assert isinstance(typed, Task)

    def test_name(self, task: RewriteTask) -> None:
        assert task.name == "rewrite"


class TestProblems:
    def test_prompt_is_the_statement(self, task: RewriteTask) -> None:
        problem = task.sample_problem(random.Random(0))
        assert task.prompt(problem).startswith("prove: ")

    def test_sample_problem_respects_the_split(self, task: RewriteTask) -> None:
        for seed in SEEDS:
            problem = task.sample_problem(random.Random(seed), split="test")
            assert split_of(problem.lhs, problem.rhs) == "test"


class TestReward:
    def test_reference_solution_earns_full_reward(self, task: RewriteTask) -> None:
        for seed in SEEDS:
            problem = task.sample_problem(random.Random(seed))
            assert task.reward(problem, task.solution(problem)) == 1.0

    def test_invalid_completion_earns_zero(self, task: RewriteTask) -> None:
        problem = task.sample_problem(random.Random(0))
        assert task.reward(problem, "qed") == 0.0

    def test_pathological_completion_earns_zero(self, task: RewriteTask) -> None:
        problem = task.sample_problem(random.Random(0))
        assert task.reward(problem, "(" * 5_000 + "a" + ")" * 5_000 + "\nqed") == 0.0

    def test_verify_explains_the_failure(self, task: RewriteTask) -> None:
        problem = task.sample_problem(random.Random(0))
        verdict = task.verify(problem, task.solution(problem).removesuffix("qed"))
        assert not verdict.ok
        assert "qed" in verdict.message


class TestPretrainDocument:
    """A raw rewrite chain: a start expression, then one legal rewrite per line."""

    def chains(self, task: RewriteTask) -> list[str]:
        return [task.pretrain_document(random.Random(seed)) for seed in SEEDS]

    def expressions(self, chain: str) -> list[Expr]:
        start, *step_lines = chain.splitlines()
        steps = [STEP_PATTERN.fullmatch(line) for line in step_lines]
        return [parse(start), *(parse(m["expr"]) for m in steps if m)]

    def test_is_a_chain_of_legal_rewrites(self, task: RewriteTask) -> None:
        for chain in self.chains(task):
            exprs = self.expressions(chain)
            assert check_proof(f"{chain}\nqed", exprs[0], exprs[-1]).ok

    def test_has_no_statement_and_no_qed(self, task: RewriteTask) -> None:
        for chain in self.chains(task):
            assert not chain.startswith("prove:")
            assert not chain.endswith("qed")

    def test_every_expression_respects_max_size(self, task: RewriteTask) -> None:
        for chain in self.chains(task):
            assert all(size(e) <= task.max_size for e in self.expressions(chain))
