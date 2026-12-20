"""Unbiased pass@k estimation, result aggregation, and report persistence.

Pure Python with no torch, model, or task imports.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_KS = (1, 4, 8, 16)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k for one problem (Chen et al., 2021).

    Given `n` independent samples of which `c` pass, returns the exact
    probability that a uniformly random subset of `k` samples contains at least
    one passing sample:

        1 - C(n - c, k) / C(n, k)

    Computed with Python's arbitrary-precision `math.comb` so there is no
    floating-point overflow or catastrophic cancellation.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    if not 1 <= k <= n:
        raise ValueError(f"k must be in [1, {n}], got {k}")
    if not 0 <= c <= n:
        raise ValueError(f"c must be in [0, {n}], got {c}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def resolve_ks(n_samples: int, ks: Sequence[int] | None = None) -> tuple[int, ...]:
    """Validate and deduplicate `ks` against `n_samples`, or pick defaults that fit."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples}")
    if ks is None:
        return tuple(k for k in DEFAULT_KS if k <= n_samples) or (1,)
    if not ks:
        raise ValueError("ks must contain at least one k")
    unique = tuple(sorted(set(ks)))
    if unique[0] < 1 or unique[-1] > n_samples:
        raise ValueError(f"every k must be in [1, {n_samples}], got {list(unique)}")
    return unique


@dataclass(frozen=True)
class Outcome:
    """The result of scoring one completion against one problem."""

    ok: bool
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.ok and self.reason is not None:
            raise ValueError(f"passing outcome must have reason=None, got {self.reason!r}")
        if not self.ok and not self.reason:
            raise ValueError("failing outcome must carry a non-empty reason")


@dataclass(frozen=True)
class ProblemEval:
    """All scored completions for one problem, tagged with its difficulty bucket."""

    difficulty: int | str
    outcomes: tuple[Outcome, ...]

    def __post_init__(self) -> None:
        if not self.outcomes:
            raise ValueError("outcomes must contain at least one sample")

    @property
    def n_samples(self) -> int:
        return len(self.outcomes)

    @property
    def n_correct(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.ok)


@dataclass(frozen=True)
class GroupMetrics:
    """Aggregated pass@k and failure counts over a slice of problems."""

    n_problems: int
    pass_at_k: dict[int, float]
    failure_reasons: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_problems": self.n_problems,
            "pass_at_k": {str(k): value for k, value in self.pass_at_k.items()},
            "failure_reasons": dict(self.failure_reasons),
        }


@dataclass(frozen=True)
class EvalSummary:
    """Overall evaluation metrics plus a per-difficulty breakdown."""

    overall: GroupMetrics
    by_difficulty: dict[str, GroupMetrics]
    ks: tuple[int, ...]
    n_samples: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "ks": list(self.ks),
            "overall": self.overall.to_dict(),
            "by_difficulty": {key: group.to_dict() for key, group in self.by_difficulty.items()},
        }


def summarize(results: Sequence[ProblemEval], ks: Sequence[int] | None = None) -> EvalSummary:
    """Aggregate per-problem outcomes into overall and per-difficulty pass@k."""
    if not results:
        raise ValueError("results must contain at least one problem")
    n_samples = results[0].n_samples
    if any(result.n_samples != n_samples for result in results):
        raise ValueError("every problem must have the same number of samples")
    resolved_ks = resolve_ks(n_samples, ks)

    buckets: dict[int | str, list[ProblemEval]] = defaultdict(list)
    for result in results:
        buckets[result.difficulty].append(result)

    keys: list[int | str] = (
        sorted(int(k) for k in buckets)
        if all(isinstance(k, int) and not isinstance(k, bool) for k in buckets)
        else sorted(buckets, key=str)
    )
    by_difficulty = {str(key): _aggregate_group(buckets[key], resolved_ks) for key in keys}
    return EvalSummary(
        overall=_aggregate_group(results, resolved_ks),
        by_difficulty=by_difficulty,
        ks=resolved_ks,
        n_samples=n_samples,
    )


def save_eval(
    path: str | Path,
    summary: EvalSummary,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Write an evaluation report atomically as JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    record = dict(metadata or {}) | summary.to_dict()
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(out)
    return out


def _aggregate_group(results: Sequence[ProblemEval], ks: tuple[int, ...]) -> GroupMetrics:
    n_problems = len(results)
    scores = {
        k: sum(pass_at_k(r.n_samples, r.n_correct, k) for r in results) / n_problems for k in ks
    }
    counts = Counter(
        outcome.reason
        for result in results
        for outcome in result.outcomes
        if not outcome.ok and outcome.reason is not None
    )
    ordered_reasons = dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
    return GroupMetrics(
        n_problems=n_problems,
        pass_at_k=scores,
        failure_reasons=ordered_reasons,
    )
