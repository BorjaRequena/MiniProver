"""The interface every task implements.

Task abstraction for data, training and eval code. This allows the tasks and the
model to evolve independently.
"""

from __future__ import annotations

import random
from typing import Literal, Protocol, runtime_checkable

Split = Literal["train", "test"]


@runtime_checkable
class Task[P](Protocol):
    """A task over problems of type P (e.g. Theorem)."""

    @property
    def name(self) -> str: ...

    def pretrain_document(self, rng: random.Random) -> str:
        """Unstructured domain text for pre-training."""
        ...

    def sample_problem(self, rng: random.Random, split: Split = "train") -> P:
        """A random problem from the given split."""
        ...

    def prompt(self, problem: P) -> str:
        """The problem statement the model is conditioned on."""
        ...

    def solution(self, problem: P) -> str:
        """A reference solution, used for mid-training and SFT data."""
        ...

    def reward(self, problem: P, completion: str) -> float:
        """Score a model completion (template already stripped) in [0, 1].

        Must return for any text: malformed output is a wrong answer and scores
        0. Raising means the verifier itself is broken, so the RL loop should
        stop instead of scoring the sample.
        """
        ...
