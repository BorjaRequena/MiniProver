"""Tests for rollout collection, exact masking, and DAPO dynamic sampling."""

from __future__ import annotations

import random

import torch

from miniprover.model import ModelConfig, Transformer
from miniprover.rl.rollout import collect_rollouts
from miniprover.tasks import Split
from miniprover.tokenizer import CharTokenizer


class _StubTask:
    """Tiny deterministic task whose reward toggles by completion content or prompt index."""

    name = "stub"

    def __init__(self, mode: str = "mixed_even") -> None:
        self.mode = mode
        self._counter = 0

    def sample_problem(self, rng: random.Random, split: Split = "train") -> int:
        _ = rng, split
        idx = self._counter
        self._counter += 1
        return idx

    def prompt(self, problem: int) -> str:
        # Vary prompt length across problems so left-padding is exercised.
        return f"prove {'a' * (1 + problem % 4)} = b"

    def solution(self, problem: int) -> str:
        _ = problem
        return "qed"

    def pretrain_document(self, rng: random.Random) -> str:
        _ = rng
        return "a = b"

    def reward(self, problem: int, completion: str) -> float:
        if self.mode == "mixed_even":
            # Even problems always get 0 (zero-variance); odd problems vary with completion text.
            if problem % 2 == 0:
                return 0.0
            return 1.0 if (sum(ord(ch) for ch in completion) % 2 == 0) else 0.0
        return 0.0


def _tiny_model() -> Transformer:
    torch.manual_seed(0)
    tok = CharTokenizer()
    cfg = ModelConfig(
        vocab_size=tok.vocab_size, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2, max_seq_len=128
    )
    return Transformer(cfg).eval()


class TestCollectRollouts:
    def test_shapes_mask_and_pad_lengths_without_dynamic_sampling(self) -> None:
        model = _tiny_model()
        tok = CharTokenizer()
        batch = collect_rollouts(
            model,
            tok,
            _StubTask(),
            n_prompts=3,
            group_size=4,
            max_new_tokens=12,
            temperature=1.0,
            dynamic_sampling=False,
            problem_rng=random.Random(0),
            sample_generator=torch.Generator().manual_seed(0),
        )
        assert batch.tokens.shape[0] == 12
        assert batch.pad_lengths.shape == (12,)
        assert batch.mask.shape == (12, batch.tokens.shape[1] - 1)
        assert batch.rewards.shape == (3, 4)
        assert batch.prompts_tried == 3
        # Prompt targets are always masked out; each row has at least 1 active completion token.
        assert not batch.mask[:, : batch.prompt_len - 1].any()
        assert (batch.mask.sum(dim=-1) >= 1).all()

    def test_dynamic_sampling_discards_zero_variance_groups(self) -> None:
        model = _tiny_model()
        tok = CharTokenizer()
        batch = collect_rollouts(
            model,
            tok,
            _StubTask(mode="mixed_even"),
            n_prompts=3,
            group_size=6,
            max_new_tokens=10,
            temperature=1.2,
            dynamic_sampling=True,
            max_oversample_rounds=4,
            problem_rng=random.Random(0),
            sample_generator=torch.Generator().manual_seed(1),
        )
        assert batch.prompts_tried > 3
        assert batch.n_prompts == 3
        # Every kept group must have strictly mixed rewards (neither all 0 nor all 1).
        group_sums = batch.rewards.sum(dim=-1)
        assert ((group_sums > 0) & (group_sums < 6)).all()

    def test_dynamic_sampling_falls_back_cleanly_when_no_mixed_groups_exist(self) -> None:
        model = _tiny_model()
        tok = CharTokenizer()
        batch = collect_rollouts(
            model,
            tok,
            _StubTask(mode="all_zero"),
            n_prompts=2,
            group_size=3,
            max_new_tokens=8,
            temperature=1.0,
            dynamic_sampling=True,
            max_oversample_rounds=2,
            problem_rng=random.Random(0),
            sample_generator=torch.Generator().manual_seed(0),
        )
        assert batch.n_prompts == 2
        assert batch.prompts_tried == 4
        assert batch.groups_all_fail == 4
