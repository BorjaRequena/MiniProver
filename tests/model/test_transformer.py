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


class TestLeftPadding:
    """Row 0 is a full-length sequence, row 1 a shorter one left-padded to the same
    length. The model is told how many pad tokens each row starts with; it never
    needs to know the pad token id."""

    SHORT = 5
    PAD = SEQ - SHORT

    @pytest.fixture
    def padded(self, tokens: Tensor) -> Tensor:
        out = tokens.clone()
        out[1, : self.PAD] = 0  # any id: the model must ignore it
        return out

    @pytest.fixture
    def pad_lengths(self) -> Tensor:
        return torch.tensor([0, self.PAD])

    def test_real_tokens_get_the_logits_they_get_without_padding(
        self, model: Transformer, padded: Tensor, pad_lengths: Tensor
    ) -> None:
        logits = model(padded, pad_lengths=pad_lengths)
        alone = [model(padded[:1]), model(padded[1:, self.PAD :])]
        torch.testing.assert_close(logits[0], alone[0][0], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(logits[1, self.PAD :], alone[1][0], atol=1e-5, rtol=1e-4)

    def test_pad_token_ids_do_not_matter(
        self, model: Transformer, padded: Tensor, pad_lengths: Tensor
    ) -> None:
        other = padded.clone()
        other[1, : self.PAD] = torch.arange(1, self.PAD + 1)
        a = model(padded, pad_lengths=pad_lengths)[1, self.PAD :]
        b = model(other, pad_lengths=pad_lengths)[1, self.PAD :]
        torch.testing.assert_close(a, b)

    def test_zero_pad_lengths_match_no_padding(self, model: Transformer, tokens: Tensor) -> None:
        torch.testing.assert_close(
            model(tokens, pad_lengths=torch.zeros(BATCH, dtype=torch.long)), model(tokens)
        )

    @pytest.mark.parametrize("chunks", [[6, 1, 1, 1], [3, 4, 2]], ids=["decode", "chunked"])
    def test_cached_decoding_matches_the_full_forward_pass(
        self, model: Transformer, padded: Tensor, pad_lengths: Tensor, chunks: list[int]
    ) -> None:
        caches = model.new_kv_caches(BATCH, dtype=torch.float32, device=torch.device("cpu"))
        outputs, start = [], 0
        for size in chunks:
            chunk = padded[:, start : start + size]
            outputs.append(model(chunk, kv_caches=caches, pad_lengths=pad_lengths))
            start += size
        cached = torch.cat(outputs, dim=1)
        assert torch.isfinite(cached).all(), "pad positions must not produce NaN either"
        full = model(padded, pad_lengths=pad_lengths)
        torch.testing.assert_close(cached[0], full[0])
        torch.testing.assert_close(cached[1, self.PAD :], full[1, self.PAD :])

    def test_every_logit_is_finite(
        self, model: Transformer, padded: Tensor, pad_lengths: Tensor
    ) -> None:
        assert torch.isfinite(model(padded, pad_lengths=pad_lengths)).all()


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
