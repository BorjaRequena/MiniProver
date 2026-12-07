"""Generation: cached decoding agrees with recomputing the full sequence, sampling
respects temperature and top-k, EOS handling, and the length limit."""

import pytest
import torch
from torch import Tensor

from miniprover.generation import generate, sample_next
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

    def test_rejects_generating_past_max_seq_len(self, model: Transformer, prompt: Tensor) -> None:
        with pytest.raises(ValueError, match="max_seq_len"):
            generate(model, prompt, CONFIG.max_seq_len - PROMPT_LEN + 1)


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
