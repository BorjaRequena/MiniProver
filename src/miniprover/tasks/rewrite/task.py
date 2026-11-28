"""RewriteTask: the rewrite task behind the generic `Task` protocol."""

from __future__ import annotations

import random
from dataclasses import dataclass

from ..base import Split
from .expr import size
from .generate import random_expr, random_theorem, random_walk
from .proof import Theorem, format_chain, format_proof, format_statement
from .verify import Verdict, check_proof


@dataclass(frozen=True)
class RewriteTask:
    """Prove identities by chaining rewrite rules. Implements `Task[Theorem]`."""

    max_steps: int = 6  # difficulty: max length of the walk that generates a theorem
    depth: int = 3  # max depth of the starting expression
    max_size: int = 15  # cap on expression size (distrib grows terms)
    pretrain_max_steps: int = 12  # pre-training chains are longer and keep loops

    @property
    def name(self) -> str:
        return "rewrite"

    def pretrain_document(self, rng: random.Random) -> str:
        """A raw rewrite chain: no goal, no qed, loops kept. Teaches legal moves."""
        while True:
            start = random_expr(rng, depth=rng.randint(2, self.depth + 1))
            if size(start) > self.max_size:
                continue
            n_steps = rng.randint(1, self.pretrain_max_steps)
            steps = random_walk(rng, start, n_steps, self.max_size)
            if steps:
                return format_chain(start, steps)

    def sample_problem(self, rng: random.Random, split: Split = "train") -> Theorem:
        return random_theorem(rng, self.max_steps, self.depth, self.max_size, split)

    def prompt(self, problem: Theorem) -> str:
        return format_statement(problem.lhs, problem.rhs)

    def solution(self, problem: Theorem) -> str:
        return format_proof(problem.lhs, problem.proof)

    def verify(self, problem: Theorem, completion: str) -> Verdict:
        """Full verdict with an error message, for feedback. `reward` is the scalar."""
        return check_proof(completion, problem.lhs, problem.rhs)

    def reward(self, problem: Theorem, completion: str) -> float:
        return 1.0 if self.verify(problem, completion).ok else 0.0
