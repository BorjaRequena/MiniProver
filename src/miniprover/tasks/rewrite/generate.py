"""Random theorems: sample an expression, take a random walk of rewrites, erase
loops, and the (start, end) pair is a theorem with a known proof."""

from __future__ import annotations

import random
import zlib

from ..base import Split
from .expr import CONSTANTS, OPERATORS, VARIABLES, Expr, size, to_str
from .proof import Step, Theorem
from .rules import RULES, rewrites

EARLY_LEAF_PROB = 0.3
CONSTANT_LEAF_PROB = 0.1


def random_expr(rng: random.Random, depth: int) -> Expr:
    if depth == 0 or rng.random() < EARLY_LEAF_PROB:
        return rng.choice(CONSTANTS) if rng.random() < CONSTANT_LEAF_PROB else rng.choice(VARIABLES)
    return (rng.choice(OPERATORS), random_expr(rng, depth - 1), random_expr(rng, depth - 1))


def random_walk(rng: random.Random, start: Expr, n_steps: int, max_size: int = 15) -> list[Step]:
    """Up to `n_steps` random rewrites. Picks a rule first, then a position, so
    rules with many applicable positions (commutativity) don't dominate. Never
    steps straight back to the previous expression, which would waste the step."""
    steps: list[Step] = []
    previous: Expr | None = None
    current = start
    for _ in range(n_steps):
        options: dict[str, list[Expr]] = {}
        for name, rule in RULES.items():
            candidates = [
                x
                for x in rewrites(current, rule, for_walks=True)
                if size(x) <= max_size and x != previous
            ]
            if candidates:
                options[name] = candidates
        if not options:
            break
        name = rng.choice(list(options))
        previous, current = current, rng.choice(options[name])
        steps.append(Step(current, name))
    return steps


def erase_loops(start: Expr, steps: list[Step]) -> list[Step]:
    """When a walk revisits an expression, cut it back to the first visit."""
    visited = [start]  # visited[i + 1] is the expression after kept[i]
    kept: list[Step] = []
    for step in steps:
        if step.expr in visited:
            i = visited.index(step.expr)
            visited, kept = visited[: i + 1], kept[:i]
        else:
            visited.append(step.expr)
            kept.append(step)
    return kept


def split_of(lhs: Expr, rhs: Expr) -> Split:
    """Deterministic ~10% test split by statement. `a = b` and `b = a` share a
    split, since a proof of one is a proof of the other read backwards.
    Uses crc32 because Python's built-in hash() is salted per process."""
    key = " = ".join(sorted((to_str(lhs), to_str(rhs))))
    return "test" if zlib.crc32(key.encode()) % 10 == 0 else "train"


def random_theorem(
    rng: random.Random,
    max_steps: int = 6,
    depth: int = 3,
    max_size: int = 15,
    split: Split = "train",
) -> Theorem:
    """A random theorem from `split`. Difficulty knob: `max_steps`."""
    while True:
        lhs = random_expr(rng, depth)
        steps = erase_loops(lhs, random_walk(rng, lhs, rng.randint(1, max_steps), max_size))
        if steps and split_of(lhs, steps[-1].expr) == split:
            return Theorem(lhs, steps[-1].expr, tuple(steps))
