"""Model- and task-agnostic evaluation runner: tested purely with fake completers
and lightweight tasks, without touching torch or Transformer."""

import random
from collections.abc import Sequence
from dataclasses import dataclass

import pytest

from miniprover.eval.metrics import Outcome
from miniprover.eval.runner import (
    evaluate_problems,
    make_scorer,
    sample_eval_problems,
)
from miniprover.tasks.base import Split


class FakeCompleter:
    def __init__(self, responses: dict[str, list[str]]) -> None:
        self.responses = responses

    def complete(self, prompts: Sequence[str], n_samples: int) -> list[list[str]]:
        return [self.responses[prompt][:n_samples] for prompt in prompts]


@dataclass(frozen=True)
class FakeVerdict:
    ok: bool
    message: str
    reason: str


@dataclass(frozen=True)
class MessageOnlyVerdict:
    ok: bool
    message: str


class RewardOnlyTask:
    name = "reward-only"

    def pretrain_document(self, rng: random.Random) -> str:
        return ""

    def sample_problem(self, rng: random.Random, split: Split = "train") -> int:
        return rng.randint(1, 5)

    def prompt(self, problem: int) -> str:
        return f"p{problem}"

    def solution(self, problem: int) -> str:
        return f"ok{problem}"

    def reward(self, problem: int, completion: str) -> float:
        return 1.0 if completion == f"ok{problem}" else 0.0


class VerifiableTask(RewardOnlyTask):
    def verify(self, problem: int, completion: str) -> FakeVerdict:
        if completion == f"ok{problem}":
            return FakeVerdict(True, "ok", "ok")
        return FakeVerdict(False, f"line {problem}: wrong answer", "wrong answer")


class MessageOnlyVerifiableTask(RewardOnlyTask):
    def verify(self, problem: int, completion: str) -> MessageOnlyVerdict:
        if completion == f"ok{problem}":
            return MessageOnlyVerdict(True, "ok")
        return MessageOnlyVerdict(False, "plain message")


class TestScorer:
    def test_make_scorer_prefers_verify_reason_then_message_then_reward(self) -> None:
        reward_scorer = make_scorer(RewardOnlyTask())
        assert reward_scorer(1, "ok1") == Outcome(ok=True)
        assert reward_scorer(1, "nope") == Outcome(ok=False, reason="failed")

        verify_scorer = make_scorer(VerifiableTask())
        assert verify_scorer(2, "ok2") == Outcome(ok=True)
        assert verify_scorer(2, "nope") == Outcome(ok=False, reason="wrong answer")

        message_scorer = make_scorer(MessageOnlyVerifiableTask())
        assert message_scorer(2, "nope") == Outcome(ok=False, reason="plain message")


class TestEvaluateProblems:
    def test_evaluates_with_any_completer_and_groups_by_difficulty(self) -> None:
        task = VerifiableTask()
        completer = FakeCompleter({"p1": ["ok1", "bad"], "p2": ["bad", "bad"]})
        summary = evaluate_problems(
            [1, 2],
            completer=completer,
            prompt_fn=task.prompt,
            score_fn=make_scorer(task),
            difficulty_fn=lambda p: p,
            n_samples=2,
            ks=(1, 2),
        )
        assert summary.overall.pass_at_k[1] == pytest.approx(0.25)
        assert summary.overall.pass_at_k[2] == pytest.approx(0.5)
        assert summary.by_difficulty["1"].pass_at_k[2] == pytest.approx(1.0)
        assert summary.by_difficulty["2"].pass_at_k[2] == pytest.approx(0.0)
        assert summary.overall.failure_reasons == {"wrong answer": 3}

    def test_rejects_a_completer_that_returns_the_wrong_number_of_samples(self) -> None:
        task = RewardOnlyTask()
        bad = FakeCompleter({"p1": ["ok1"]})  # only 1 sample when 2 were requested
        with pytest.raises(ValueError, match="expected 2"):
            evaluate_problems(
                [1],
                completer=bad,
                prompt_fn=task.prompt,
                score_fn=make_scorer(task),
                n_samples=2,
                ks=(1,),
            )

    def test_sample_eval_problems_is_deterministic(self) -> None:
        task = RewardOnlyTask()
        assert sample_eval_problems(task, 5, seed=7) == sample_eval_problems(task, 5, seed=7)
