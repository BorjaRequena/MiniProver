"""Causal self-attention: an explicit reference implementation, tested on its own,
then used as the oracle for the fused (scaled_dot_product_attention) module."""

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from miniprover.model.layers import CausalSelfAttention, RoPE

BATCH, SEQ, D_MODEL, N_HEADS = 2, 7, 32, 4
D_HEAD = D_MODEL // N_HEADS
SEED = 0


def reference_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Causal attention written out: scores, mask, softmax, weighted sum.

    Args:
        q (Tensor): queries with shape (batch_size, n_heads, q_len, d_head)
        k (Tensor): keys with shape (batch_size, n_heads, kv_len, d_head), q_len <= kv_len
        v (Tensor): values with shape (batch_size, n_heads, kv_len, d_head)
    Returns:
        Tensor: shape (batch_size, n_heads, q_len, d_head), in the dtype of q.

    The queries are the *last* q_len positions, so query i attends to keys
    0 .. kv_len - q_len + i (a bottom-right aligned mask: what decoding with a
    KV cache needs).
    """
    scale = k.shape[-1] ** -0.5
    q_len = q.shape[-2]
    kv_len = k.shape[-2]
    diagonal = kv_len - q_len
    causal_mask = torch.tril(
        torch.ones(q_len, kv_len, device=q.device, dtype=torch.bool), diagonal=diagonal
    )
    scores = q @ k.transpose(-1, -2) * scale
    scores.masked_fill_(~causal_mask, float("-inf"))
    weights = scores.float().softmax(dim=-1).to(q.dtype)
    return weights @ v


def generator() -> torch.Generator:
    return torch.Generator().manual_seed(SEED)


def qkv(seq: int = SEQ) -> tuple[Tensor, Tensor, Tensor]:
    q, k, v = torch.randn(3, BATCH, N_HEADS, seq, D_HEAD, generator=generator())
    return q, k, v


@pytest.fixture
def attn() -> CausalSelfAttention:
    torch.manual_seed(SEED)
    return CausalSelfAttention(D_MODEL, N_HEADS, RoPE())


@pytest.fixture
def x() -> Tensor:
    return torch.randn(BATCH, SEQ, D_MODEL, generator=generator())


class TestReference:
    def test_matches_sdpa_when_queries_and_keys_have_the_same_length(self) -> None:
        q, k, v = qkv()
        expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.testing.assert_close(reference_attention(q, k, v), expected)

    def test_first_query_copies_the_first_value(self) -> None:
        q, k, v = qkv()
        torch.testing.assert_close(reference_attention(q, k, v)[..., 0, :], v[..., 0, :])

    def test_one_query_against_a_prefix_matches_that_row(self) -> None:
        # decoding step t: one new query, keys/values for positions 0..t
        q, k, v = qkv()
        full = reference_attention(q, k, v)
        for t in range(SEQ):
            step = reference_attention(q[..., t : t + 1, :], k[..., : t + 1, :], v[..., : t + 1, :])
            torch.testing.assert_close(step, full[..., t : t + 1, :])

    def test_bf16_inputs_give_bf16_outputs_close_to_fp32(self) -> None:
        q, k, v = qkv()
        out = reference_attention(q.bfloat16(), k.bfloat16(), v.bfloat16())
        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(out.float(), reference_attention(q, k, v), atol=3e-2, rtol=3e-2)


class TestModule:
    def test_output_has_the_input_shape(self, attn: CausalSelfAttention, x: Tensor) -> None:
        assert attn(x).shape == x.shape

    def test_has_four_bias_free_projections(self, attn: CausalSelfAttention) -> None:
        params = list(attn.parameters())
        assert len(params) == 4
        assert all(p.shape == (D_MODEL, D_MODEL) for p in params)

    def test_matches_the_reference(self, attn: CausalSelfAttention, x: Tensor) -> None:
        def heads(t: Tensor) -> Tensor:
            return t.view(BATCH, SEQ, N_HEADS, D_HEAD).transpose(1, 2)

        positions = torch.arange(SEQ)
        q = attn.rope(heads(attn.w_q(x)), positions)
        k = attn.rope(heads(attn.w_k(x)), positions)
        v = heads(attn.w_v(x))
        expected = attn.w_o(reference_attention(q, k, v).transpose(1, 2).flatten(-2))
        torch.testing.assert_close(attn(x), expected)

    @pytest.mark.parametrize("t", [0, 3, SEQ - 2])
    def test_future_tokens_do_not_affect_the_past(
        self, attn: CausalSelfAttention, x: Tensor, t: int
    ) -> None:
        changed = x.clone()
        changed[:, t + 1 :] = torch.randn(BATCH, SEQ - t - 1, D_MODEL, generator=generator())
        out, out_changed = attn(x), attn(changed)
        torch.testing.assert_close(out_changed[:, : t + 1], out[:, : t + 1])
        assert not torch.allclose(out_changed[:, t + 1 :], out[:, t + 1 :])

    @pytest.mark.parametrize("shift", [1, 37])
    def test_shifting_every_position_does_not_change_the_output(
        self, attn: CausalSelfAttention, x: Tensor, shift: int
    ) -> None:
        # RoPE makes scores depend only on relative positions, and v is not rotated
        positions = torch.arange(SEQ)
        torch.testing.assert_close(
            attn(x, positions + shift), attn(x, positions), atol=1e-5, rtol=1e-4
        )
