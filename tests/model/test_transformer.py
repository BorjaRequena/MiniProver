"""The assembled model: shapes, causality, cached decoding, parameter count, init."""

import pytest
import torch
from torch import Tensor

from miniprover.model import ModelConfig, Transformer

VOCAB, BATCH, SEQ = 50, 2, 9
SEED = 0
CONFIG = ModelConfig(VOCAB, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=16)


def generator() -> torch.Generator:
    return torch.Generator().manual_seed(SEED)


@pytest.fixture
def model() -> Transformer:
    torch.manual_seed(SEED)
    return Transformer(CONFIG)


@pytest.fixture
def tokens() -> Tensor:
    return torch.randint(0, VOCAB, (BATCH, SEQ), generator=generator())


def n_params(model: Transformer) -> int:
    return sum(p.numel() for p in model.parameters())  # shared (tied) parameters count once


class TestForward:
    def test_maps_tokens_to_logits(self, model: Transformer, tokens: Tensor) -> None:
        logits = model(tokens)
        assert logits.shape == (BATCH, SEQ, VOCAB)
        assert logits.dtype == torch.float32

    @pytest.mark.parametrize("t", [0, 4])
    def test_future_tokens_do_not_affect_past_logits(
        self, model: Transformer, tokens: Tensor, t: int
    ) -> None:
        changed = tokens.clone()
        changed[:, t + 1 :] = (changed[:, t + 1 :] + 1) % VOCAB
        torch.testing.assert_close(model(changed)[:, : t + 1], model(tokens)[:, : t + 1])

    def test_rejects_sequences_longer_than_max_seq_len(self, model: Transformer) -> None:
        with pytest.raises(ValueError, match="Maximum sequence length exceeded"):
            model(torch.zeros(1, CONFIG.max_seq_len + 1, dtype=torch.long))

    def test_every_parameter_gets_a_finite_gradient(
        self, model: Transformer, tokens: Tensor
    ) -> None:
        model(tokens).logsumexp(-1).mean().backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, name
            assert torch.isfinite(p.grad).all(), name


class TestCachedDecoding:
    @pytest.mark.parametrize("chunks", [[4, 1, 1, 1, 1, 1], [3, 4, 2]], ids=["decode", "chunked"])
    def test_matches_the_full_forward_pass(
        self, model: Transformer, tokens: Tensor, chunks: list[int]
    ) -> None:
        caches = model.new_kv_caches(BATCH, dtype=torch.float32, device=torch.device("cpu"))
        outputs, start = [], 0
        for size in chunks:
            outputs.append(model(tokens[:, start : start + size], kv_caches=caches))
            start += size
        torch.testing.assert_close(torch.cat(outputs, dim=1), model(tokens))

    def test_cache_overflow_raises(self, model: Transformer) -> None:
        caches = model.new_kv_caches(1, dtype=torch.float32, device=torch.device("cpu"))
        model(torch.zeros(1, CONFIG.max_seq_len, dtype=torch.long), kv_caches=caches)
        with pytest.raises(ValueError, match="Maximum sequence length exceeded"):
            model(torch.zeros(1, 1, dtype=torch.long), kv_caches=caches)


class TestParameters:
    def test_lm_head_is_tied_to_the_embedding(self, model: Transformer) -> None:
        assert model.lm_head.weight is model.embed.weight

    def test_exact_count(self, model: Transformer) -> None:
        d, h = CONFIG.d_model, CONFIG.ffn_hidden_dim
        d_kv = CONFIG.n_kv_heads * CONFIG.d_head
        attention = 2 * d * d + 2 * d * d_kv  # q, o: d -> d; k, v: d -> d_kv
        mlp = 3 * d * h
        norms = 2 * d
        per_layer = attention + mlp + norms
        expected = CONFIG.n_layers * per_layer + d + VOCAB * d  # + final norm + tied embedding
        assert n_params(model) == expected

    @pytest.mark.parametrize(("d_model", "n_layers"), [(256, 6), (384, 8)])
    def test_non_embedding_count_is_about_12_l_d_squared_for_mha(
        self, d_model: int, n_layers: int
    ) -> None:
        # the textbook 12·L·d² assumes MHA (4d² attention) and an 8d² MLP
        config = ModelConfig(
            VOCAB, d_model=d_model, n_layers=n_layers, n_heads=4, n_kv_heads=4, ffn_multiple_of=1
        )
        model = Transformer(config)
        non_embedding = n_params(model) - model.embed.weight.numel()
        assert non_embedding == pytest.approx(12 * n_layers * d_model**2, rel=0.01)


class TestInit:
    def test_residual_projections_are_scaled_down_by_depth(self, model: Transformer) -> None:
        expected = CONFIG.init_std / (2 * CONFIG.n_layers) ** 0.5
        residual = [
            p
            for name, p in model.named_parameters()
            if name.endswith(("w_o.weight", "w_down.weight"))
        ]
        assert len(residual) == 2 * CONFIG.n_layers
        for w in residual:
            assert w.std().item() == pytest.approx(expected, rel=0.2)

    def test_norm_gains_start_at_one(self, model: Transformer) -> None:
        for name, p in model.named_parameters():
            if p.dim() == 1:
                assert torch.equal(p, torch.ones_like(p)), name
