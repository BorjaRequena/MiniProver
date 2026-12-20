"""ModelCompleter: batched KV-cached generation adapter over Transformer."""

import pytest
import torch

from miniprover.eval.completer import ModelCompleter, SamplingConfig, format_prompt
from miniprover.model import ModelConfig, Transformer
from miniprover.tokenizer import CharTokenizer

TINY = ModelConfig(vocab_size=50, d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, max_seq_len=64)


@pytest.fixture
def model() -> Transformer:
    torch.manual_seed(0)
    return Transformer(TINY).eval()


class TestSamplingConfigAndFormat:
    def test_formats_chat_and_plain_prompts(self) -> None:
        assert format_prompt("prove: a = a", "chat") == "<|bos|><|user|>prove: a = a<|assistant|>"
        assert format_prompt("prove: a = a", "plain") == "<|bos|>prove: a = a\n"

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"temperature": -0.1}, "temperature"),
            ({"top_k": 0}, "top_k"),
            ({"top_p": 0.0}, "top_p"),
            ({"top_p": 1.1}, "top_p"),
            ({"max_new_tokens": 0}, "max_new_tokens"),
            ({"batch_size": 0}, "batch_size"),
        ],
    )
    def test_rejects_invalid_sampling_arguments(
        self, kwargs: dict[str, object], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            SamplingConfig(**kwargs)  # ty: ignore[invalid-argument-type]


class TestModelCompleter:
    def test_returns_n_samples_per_prompt_and_is_reproducible(
        self, model: Transformer, tokenizer: CharTokenizer
    ) -> None:
        sampling = SamplingConfig(temperature=0.8, max_new_tokens=12, batch_size=3, seed=42)
        prompts = ["prove: a+b = b+a", "prove: a*1 = a"]
        a = ModelCompleter(model, tokenizer, sampling).complete(prompts, n_samples=2)
        b = ModelCompleter(model, tokenizer, sampling).complete(prompts, n_samples=2)

        assert a == b
        assert len(a) == len(prompts)
        assert all(len(samples) == 2 for samples in a)
        assert all("<|eos|>" not in text for samples in a for text in samples)

    def test_rejects_multiple_greedy_samples(
        self, model: Transformer, tokenizer: CharTokenizer
    ) -> None:
        completer = ModelCompleter(
            model, tokenizer, SamplingConfig(temperature=0.0, max_new_tokens=8)
        )
        with pytest.raises(ValueError, match="greedy"):
            completer.complete(["prove: a = a"], n_samples=2)

    def test_restores_model_training_mode(
        self, model: Transformer, tokenizer: CharTokenizer
    ) -> None:
        model.train()
        completer = ModelCompleter(
            model, tokenizer, SamplingConfig(temperature=0.0, max_new_tokens=4)
        )
        completer.complete(["prove: a = a"], n_samples=1)
        assert model.training
