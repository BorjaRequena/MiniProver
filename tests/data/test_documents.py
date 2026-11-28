import random

import pytest

from miniprover.data.documents import make_document, sft_pair
from miniprover.tasks.rewrite.task import RewriteTask


class TestMakeDocument:
    def test_pretrain_document_is_the_tasks_raw_text(self, task: RewriteTask) -> None:
        document = make_document(task, "pretrain", random.Random(0))
        assert document == task.pretrain_document(random.Random(0))

    def test_midtrain_document_is_the_statement_then_the_solution(self, task: RewriteTask) -> None:
        problem = task.sample_problem(random.Random(0))
        document = make_document(task, "midtrain", random.Random(0))
        assert document == f"{task.prompt(problem)}\n{task.solution(problem)}"

    def test_rejects_unknown_kinds(self, task: RewriteTask) -> None:
        with pytest.raises(ValueError, match="unknown document kind"):
            make_document(task, "sft", random.Random(0))  # ty: ignore[invalid-argument-type]


class TestSftPair:
    def test_is_the_prompt_and_its_reference_solution(self, task: RewriteTask) -> None:
        problem = task.sample_problem(random.Random(0))
        assert sft_pair(task, random.Random(0)) == (task.prompt(problem), task.solution(problem))
