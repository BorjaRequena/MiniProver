"""Generation: cached decoding agrees with recomputing the full sequence, sampling
respects temperature, top-k and top-p, EOS handling, the length limit, and
left-padded batches of prompts with different lengths."""

import dataclasses
from typing import Any

import pytest
import torch
from torch import Tensor

from miniprover.generation import generate, left_pad, sample_next
from miniprover.model import ModelConfig, Transformer

VOCAB, BATCH, PROMPT_LEN, NEW = 50, 2, 5, 8
SEED = 0
CONFIG = ModelConfig(VOCAB, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=16)


def generator() -> torch.Generator:
    return torch.Generator().manual_seed(SEED)


@pytest.fixture
def model() -> Transformer:
    torch.manual_seed(SEED)
    return Transformer(CONFIG)


@pytest.fixture
def prompt() -> Tensor:
    return torch.randint(0, VOCAB, (BATCH, PROMPT_LEN), generator=generator())


def greedy_without_cache(model: Transformer, prompt: Tensor, n: int) -> Tensor:
    """The slow, obviously correct loop: rerun the whole sequence every step."""
    ids = prompt
    with torch.inference_mode():
        for _ in range(n):
            ids = torch.cat([ids, model(ids)[:, -1].argmax(-1, keepdim=True)], dim=1)
    return ids


class TestGenerate:
    def test_greedy_with_cache_matches_recomputing_everything(
        self, model: Transformer, prompt: Tensor
    ) -> None:
        out = generate(model, prompt, NEW, temperature=0)
        assert torch.equal(out, greedy_without_cache(model, prompt, NEW))

    def test_returns_the_prompt_followed_by_new_tokens(
        self, model: Transformer, prompt: Tensor
    ) -> None:
        out = generate(model, prompt, NEW, generator=generator())
        assert out.shape == (BATCH, PROMPT_LEN + NEW)
        assert torch.equal(out[:, :PROMPT_LEN], prompt)

    def test_seeded_sampling_is_reproducible(self, model: Transformer, prompt: Tensor) -> None:
        a = generate(model, prompt, NEW, generator=generator())
        b = generate(model, prompt, NEW, generator=generator())
        assert torch.equal(a, b)

    def test_stops_once_every_sequence_emitted_eos(self, model: Transformer) -> None:
        prompt = torch.randint(0, VOCAB, (1, PROMPT_LEN), generator=generator())
        first = generate(model, prompt, 1, temperature=0)[0, -1].item()
        out = generate(model, prompt, NEW, temperature=0, eos_id=int(first))
        assert out.shape == (1, PROMPT_LEN + 1)

    def test_finished_rows_keep_emitting_eos_while_others_continue(
        self, model: Transformer, prompt: Tensor
    ) -> None:
        greedy = greedy_without_cache(model, prompt, NEW)[:, PROMPT_LEN:]
        eos = int(greedy[0, 0])
        assert greedy[1, 0] != eos, "precondition: only row 0 stops at the first step"

        out = generate(model, prompt, NEW, temperature=0, eos_id=eos)[:, PROMPT_LEN:]

        finished = (greedy == eos).cummax(dim=1).values
        expected = greedy.masked_fill(finished, eos)
        all_finished = finished.all(dim=0).nonzero()
        n = int(all_finished[0]) + 1 if len(all_finished) else NEW
        assert torch.equal(out, expected[:, :n])

    def test_tiny_top_p_is_greedy(self, model: Transformer, prompt: Tensor) -> None:
        out = generate(model, prompt, NEW, top_p=1e-6, generator=generator())
        assert torch.equal(out, generate(model, prompt, NEW, temperature=0))

    def test_rejects_generating_past_max_seq_len(self, model: Transformer, prompt: Tensor) -> None:
        with pytest.raises(ValueError, match="max_seq_len"):
            generate(model, prompt, CONFIG.max_seq_len - PROMPT_LEN + 1)


class TestLeftPad:
    def test_pads_on_the_left_to_the_longest_prompt(self) -> None:
        ids, pad_lengths = left_pad([[1, 2, 3], [4, 5], [6]], pad_id=0)
        assert ids.tolist() == [[1, 2, 3], [0, 4, 5], [0, 0, 6]]
        assert pad_lengths.tolist() == [0, 1, 2]
        assert ids.dtype == pad_lengths.dtype == torch.long

    @pytest.mark.parametrize("prompts", [[], [[1, 2], []]], ids=["no-prompts", "empty-prompt"])
    def test_rejects_missing_tokens(self, prompts: list[list[int]]) -> None:
        with pytest.raises(ValueError, match="prompt"):
            left_pad(prompts, pad_id=0)


class TestBatchedPrompts:
    PROMPTS = ([3, 14, 15, 9, 2], [6, 5], [35, 8, 9, 7])

    @pytest.fixture
    def model(self) -> Transformer:
        """Large init weights: at std 0.02 a tiny model barely reads its context, so
        attending to pad tokens would not change its greedy tokens."""
        torch.manual_seed(SEED)
        return Transformer(dataclasses.replace(CONFIG, init_std=1.0))

    def test_each_row_matches_generating_its_prompt_alone(self, model: Transformer) -> None:
        ids, pad_lengths = left_pad(self.PROMPTS, pad_id=0)
        out = generate(model, ids, NEW, pad_lengths=pad_lengths, temperature=0)
        for row, (p, n_pad) in enumerate(zip(self.PROMPTS, pad_lengths.tolist(), strict=True)):
            alone = generate(model, torch.tensor([p]), NEW, temperature=0)
            assert torch.equal(out[row, n_pad:], alone[0]), f"row {row}"

    @pytest.mark.parametrize(
        "pad_lengths", [[0, 5, 1], [0, -1, 1], [0, 1]], ids=["all-pad-row", "negative", "shape"]
    )
    def test_rejects_invalid_pad_lengths(self, model: Transformer, pad_lengths: list[int]) -> None:
        ids, _ = left_pad(self.PROMPTS, pad_id=0)
        with pytest.raises(ValueError, match="pad_lengths"):
            generate(model, ids, NEW, pad_lengths=torch.tensor(pad_lengths))

    def test_pad_id_does_not_matter(self, model: Transformer) -> None:
        ids, pad_lengths = left_pad(self.PROMPTS, pad_id=0)
        other, _ = left_pad(self.PROMPTS, pad_id=VOCAB - 1)
        a = generate(model, ids, NEW, pad_lengths=pad_lengths, temperature=0)
        b = generate(model, other, NEW, pad_lengths=pad_lengths, temperature=0)
        assert torch.equal(a[:, -NEW:], b[:, -NEW:])


class TestSampleNext:
    LOGITS = torch.tensor([[0.0, 3.0, 1.0, 2.0, -1.0]])

    def test_temperature_zero_is_argmax(self) -> None:
        assert sample_next(self.LOGITS, temperature=0).tolist() == [1]

    def test_top_k_1_is_argmax(self) -> None:
        samples = [
            sample_next(self.LOGITS, top_k=1, generator=generator()).item() for _ in range(20)
        ]
        assert set(samples) == {1}

    def test_top_k_only_samples_the_k_largest(self) -> None:
        g = generator()
        logits = self.LOGITS.expand(1000, -1)
        assert set(sample_next(logits, top_k=3, generator=g).tolist()) == {1, 2, 3}

    def test_low_temperature_concentrates_on_the_argmax(self) -> None:
        g = generator()
        logits = self.LOGITS.expand(1000, -1)
        hot = (sample_next(logits, temperature=2.0, generator=g) == 1).float().mean()
        cold = (sample_next(logits, temperature=0.2, generator=g) == 1).float().mean()
        assert cold > 0.99 > hot

    def test_rejects_negative_temperature(self) -> None:
        with pytest.raises(ValueError, match="emperature"):
            sample_next(self.LOGITS, temperature=-0.1)

    def test_rejects_top_k_below_1(self) -> None:
        with pytest.raises(ValueError, match="top_k"):
            sample_next(self.LOGITS, top_k=0)

    def test_top_k_larger_than_the_vocab_keeps_everything(self) -> None:
        samples = sample_next(self.LOGITS.expand(2000, -1), top_k=100, generator=generator())
        assert set(samples.tolist()) == {0, 1, 2, 3, 4}


class TestTopP:
    """softmax(LOGITS) ≈ [.03, .64, .09, .23, .01]. Sorted, the cumulative mass is
    .64 (token 1), .87 (+3), .96 (+2), .99 (+0), 1.0 (+4)."""

    LOGITS = TestSampleNext.LOGITS

    def samples(self, logits: Tensor, n: int = 2000, **kwargs: Any) -> set[int]:
        out = sample_next(logits.expand(n, -1), generator=generator(), **kwargs)
        return set(out.tolist())

    def test_tiny_top_p_keeps_only_the_argmax(self) -> None:
        assert self.samples(self.LOGITS, top_p=1e-6) == {1}

    @pytest.mark.parametrize(
        ("top_p", "kept"), [(0.5, {1}), (0.7, {1, 3}), (0.9, {1, 2, 3}), (0.98, {0, 1, 2, 3})]
    )
    def test_keeps_the_smallest_set_whose_mass_reaches_top_p(
        self, top_p: float, kept: set[int]
    ) -> None:
        assert self.samples(self.LOGITS, top_p=top_p) == kept

    def test_kept_tokens_keep_their_relative_probabilities(self) -> None:
        # top_p=0.7 keeps {1, 3}: P(1) = .64 / (.64 + .23) ≈ .73 after renormalizing
        n = 20_000
        out = sample_next(self.LOGITS.expand(n, -1), top_p=0.7, generator=generator())
        probs = self.LOGITS.softmax(dim=-1)[0]
        expected = float(probs[1] / (probs[1] + probs[3]))
        assert float((out == 1).float().mean()) == pytest.approx(expected, abs=0.02)

    def test_top_p_1_keeps_every_token(self) -> None:
        assert self.samples(self.LOGITS, n=5000, top_p=1.0) == {0, 1, 2, 3, 4}

    def test_temperature_is_applied_before_top_p(self) -> None:
        # at T=0.5 the sorted mass is .87 (token 1), .98 (+3): top_p=0.9 keeps {1, 3}
        assert self.samples(self.LOGITS, temperature=0.5, top_p=0.9) == {1, 3}

    def test_each_row_is_filtered_by_its_own_distribution(self) -> None:
        logits = torch.cat([self.LOGITS, self.LOGITS.roll(1, dims=-1)])  # argmax 1, then 2
        out = sample_next(logits.repeat(1000, 1), top_p=0.7, generator=generator())
        rows = out.view(1000, 2)
        assert set(rows[:, 0].tolist()) == {1, 3}
        assert set(rows[:, 1].tolist()) == {2, 4}

    def test_combines_with_top_k(self) -> None:
        assert self.samples(self.LOGITS, top_k=2, top_p=0.99) == {1, 3}

    @pytest.mark.parametrize("top_p", [0.0, -0.1, 1.5])
    def test_rejects_top_p_outside_0_1(self, top_p: float) -> None:
        with pytest.raises(ValueError, match="top_p"):
            sample_next(self.LOGITS, top_p=top_p)
