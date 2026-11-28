"""Which text each training phase sees, before templates and tokenization.

    pretrain   raw domain text from the task
    midtrain   problem statement + reference solution, as plain text
    sft        (prompt, completion) pairs; chat.py applies the template

These work for any `Task`. Note that pre-training text is not split-filtered:
raw chains may contain sub-chains of test theorems. That is acceptable for this
project, and a good exercise in decontamination later.
"""

from __future__ import annotations

import random
from typing import Any, Literal

from ..tasks import Split, Task

DocumentKind = Literal["pretrain", "midtrain"]


def midtrain_document(task: Task[Any], rng: random.Random, split: Split = "train") -> str:
    problem = task.sample_problem(rng, split)
    return f"{task.prompt(problem)}\n{task.solution(problem)}"


def sft_pair(task: Task[Any], rng: random.Random, split: Split = "train") -> tuple[str, str]:
    problem = task.sample_problem(rng, split)
    return task.prompt(problem), task.solution(problem)


def make_document(
    task: Task[Any], kind: DocumentKind, rng: random.Random, split: Split = "train"
) -> str:
    if kind == "pretrain":
        return task.pretrain_document(rng)
    if kind == "midtrain":
        return midtrain_document(task, rng, split)
    raise ValueError(f"unknown document kind: {kind!r}")
