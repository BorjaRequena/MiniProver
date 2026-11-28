import pytest

from miniprover.tasks.rewrite import RewriteTask
from miniprover.tokenizer import CharTokenizer


@pytest.fixture
def tokenizer() -> CharTokenizer:
    return CharTokenizer()


@pytest.fixture
def task() -> RewriteTask:
    return RewriteTask()
