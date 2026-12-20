"""Model- and task-agnostic evaluation loop.

Knows nothing about torch, transformers, tokenizers, or specific tasks. Callers
supply a `Completer` (prompts -> completions), a `Task` (or scorer), and an
optional difficulty function.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

from ..tasks import Task
from .metrics import EvalSummary, Outcome, ProblemEval, resolve_ks, summarize


@runtime_checkable
class Completer(Protocol):
    """Generates `n_samples` raw completion strings for each input prompt."""

    def complete(self, prompts: Sequence[str], n_samples: int) -> list[list[str]]: ...


@runtime_checkable
class _VerdictLike(Protocol):
    @property
    def ok(self) -> bool: ...

    @property
    def message(self) -> str: ...


@runtime_checkable
class Verifiable[P](Protocol):
    """Optional extension of `Task[P]` that returns a structured failure verdict."""

    def verify(self, problem: P, completion: str) -> _VerdictLike: ...


def make_scorer[P](task: Task[P]) -> Callable[[P, str], Outcome]:
    """Turn any `Task` into a scorer, using `task.verify` when available."""
    if isinstance(task, Verifiable):

        def _score_verified(problem: P, completion: str) -> Outcome:
            verdict = task.verify(problem, completion)
            if verdict.ok:
                return Outcome(ok=True)
            reason = str(getattr(verdict, "reason", verdict.message))
            return Outcome(ok=False, reason=reason)

        return _score_verified

    def _score_reward(problem: P, completion: str) -> Outcome:
        passed = task.reward(problem, completion) >= 1.0
        return Outcome(ok=True) if passed else Outcome(ok=False, reason="failed")

    return _score_reward


def evaluate_problems[P](
    problems: Sequence[P],
    *,
    completer: Completer,
    prompt_fn: Callable[[P], str],
    score_fn: Callable[[P, str], Outcome],
    n_samples: int,
    ks: Sequence[int] | None = None,
    difficulty_fn: Callable[[P], int | str] | None = None,
) -> EvalSummary:
    """Generate `n_samples` completions per problem, score them, and compute pass@k."""
    if not problems:
        raise ValueError("problems must contain at least one problem")
    resolved_ks = resolve_ks(n_samples, ks)

    prompts = [prompt_fn(problem) for problem in problems]
    completions_per_problem = completer.complete(prompts, n_samples)
    if len(completions_per_problem) != len(problems):
        raise ValueError(
            f"completer returned {len(completions_per_problem)} prompt groups, expected {len(problems)}"
        )

    results: list[ProblemEval] = []
    for problem, completions in zip(problems, completions_per_problem, strict=True):
        if len(completions) != n_samples:
            raise ValueError(
                f"completer returned {len(completions)} samples for a prompt, expected {n_samples}"
            )
        difficulty: int | str = "all" if difficulty_fn is None else difficulty_fn(problem)
        outcomes = tuple(score_fn(problem, completion) for completion in completions)
        results.append(ProblemEval(difficulty=difficulty, outcomes=outcomes))
    return summarize(results, resolved_ks)


def sample_eval_problems[P](task: Task[P], n_problems: int, *, seed: int = 0) -> list[P]:
    """Sample `n_problems` deterministic test-split problems from any `Task`."""
    if n_problems < 1:
        raise ValueError(f"n_problems must be at least 1, got {n_problems}")
    rng = random.Random(seed)
    return [task.sample_problem(rng, "test") for _ in range(n_problems)]
