"""Unbiased pass@k estimator, result aggregation, and report persistence."""

import json
from itertools import combinations
from pathlib import Path

import pytest

from miniprover.eval.metrics import (
    Outcome,
    ProblemEval,
    pass_at_k,
    resolve_ks,
    save_eval,
    summarize,
)


class TestPassAtK:
    def test_zero_correct_always_gives_zero(self) -> None:
        for k in (1, 4, 8):
            assert pass_at_k(n=8, c=0, k=k) == 0.0

    def test_enough_correct_to_guarantee_a_hit_gives_one(self) -> None:
        # With n=10, c=4 there are 6 wrong samples, so any subset of size k >= 7 must hit
        assert pass_at_k(n=10, c=4, k=7) == 1.0
        assert pass_at_k(n=10, c=10, k=1) == 1.0

    def test_k_equals_one_is_the_empirical_pass_rate(self) -> None:
        assert pass_at_k(n=16, c=5, k=1) == pytest.approx(5 / 16)

    def test_matches_exact_enumeration_over_all_subsets(self) -> None:
        n, c, k = 10, 3, 4
        samples = [True] * c + [False] * (n - c)
        subsets = list(combinations(samples, k))
        exact = sum(any(subset) for subset in subsets) / len(subsets)
        assert pass_at_k(n=n, c=c, k=k) == pytest.approx(exact)

    def test_handles_large_n_without_overflow(self) -> None:
        # C(1000, 100) exceeds float64 max (~1.8e308); math.comb must stay exact
        value = pass_at_k(n=1000, c=10, k=100)
        assert 0.0 < value < 1.0

    @pytest.mark.parametrize(
        ("n", "c", "k", "match"),
        [
            (0, 0, 1, "n must"),
            (4, 0, 0, "k must"),
            (4, 0, 5, "k must"),
            (4, -1, 1, "c must"),
            (4, 5, 1, "c must"),
        ],
    )
    def test_rejects_out_of_range_arguments(self, n: int, c: int, k: int, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            pass_at_k(n=n, c=c, k=k)


class TestResolveKs:
    def test_picks_defaults_that_fit_n_samples(self) -> None:
        assert resolve_ks(1) == (1,)
        assert resolve_ks(6) == (1, 4)
        assert resolve_ks(16) == (1, 4, 8, 16)

    def test_sorts_and_deduplicates_explicit_ks(self) -> None:
        assert resolve_ks(8, [8, 1, 4, 1]) == (1, 4, 8)

    def test_rejects_out_of_range_or_empty_ks(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            resolve_ks(4, [])
        with pytest.raises(ValueError, match="every k"):
            resolve_ks(4, [1, 8])


class TestOutcomeAndSummarize:
    def test_outcome_requires_reason_iff_failed(self) -> None:
        with pytest.raises(ValueError, match="reason=None"):
            Outcome(ok=True, reason="unexpected")
        with pytest.raises(ValueError, match="non-empty reason"):
            Outcome(ok=False)

    def test_summarizes_overall_by_difficulty_and_failure_counts(self) -> None:
        ok = Outcome(ok=True)
        bad_rule = Outcome(ok=False, reason="bad rule")
        no_qed = Outcome(ok=False, reason="no qed")

        results = [
            ProblemEval(difficulty=2, outcomes=(ok, bad_rule, no_qed, bad_rule)),
            ProblemEval(difficulty=1, outcomes=(ok, ok, ok, ok)),
            ProblemEval(difficulty=1, outcomes=(no_qed, no_qed, no_qed, ok)),
        ]
        summary = summarize(results, ks=(4, 1, 2))

        assert summary.ks == (1, 2, 4)
        assert list(summary.by_difficulty) == ["1", "2"]
        assert summary.by_difficulty["1"].n_problems == 2
        assert summary.by_difficulty["1"].pass_at_k[1] == pytest.approx((1.0 + 0.25) / 2)
        assert summary.by_difficulty["1"].pass_at_k[4] == pytest.approx(1.0)
        assert summary.by_difficulty["2"].pass_at_k[1] == pytest.approx(0.25)
        assert summary.by_difficulty["2"].pass_at_k[2] == pytest.approx(pass_at_k(4, 1, 2))
        # overall counts: no qed appears 4 times, bad rule appears 2 times
        assert list(summary.overall.failure_reasons.items()) == [("no qed", 4), ("bad rule", 2)]

        as_dict = summary.to_dict()
        assert as_dict["n_samples"] == 4
        assert as_dict["ks"] == [1, 2, 4]
        assert "n_samples" not in as_dict["overall"]
        assert as_dict["overall"]["pass_at_k"]["1"] == pytest.approx(summary.overall.pass_at_k[1])

    def test_save_eval_writes_json_atomically_with_metadata(self, tmp_path: Path) -> None:
        summary = summarize(
            [ProblemEval(difficulty=1, outcomes=(Outcome(ok=True), Outcome(ok=False, reason="x")))]
        )
        out = save_eval(tmp_path / "nested" / "eval.json", summary, metadata={"task": "demo"})
        assert out.exists()
        assert not out.with_suffix(".tmp").exists()
        record = json.loads(out.read_text())
        assert record["task"] == "demo"
        assert record["n_samples"] == 2
        assert record["overall"]["pass_at_k"]["1"] == pytest.approx(0.5)

    def test_rejects_k_larger_than_n_samples(self) -> None:
        results = [
            ProblemEval(difficulty=1, outcomes=(Outcome(ok=True), Outcome(ok=False, reason="x")))
        ]
        with pytest.raises(ValueError, match="every k"):
            summarize(results, ks=(1, 4))
