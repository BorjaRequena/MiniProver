"""Causal self-attention: an explicit reference implementation, tested on its own,
then used as the oracle for the fused (scaled_dot_product_attention) module.
Every test runs for MQA, GQA and MHA (1, 2 and 4 key/value heads for 4 query heads)."""

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from miniprover.model.layers import CausalSelfAttention, RoPE

BATCH, SEQ, D_MODEL, N_HEADS = 2, 7, 32, 4
D_HEAD = D_MODEL // N_HEADS
SEED = 0


def reference_attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None) -> Tensor:
    """Causal attention written out: scores, mask, softmax, weighted sum.

    Args:
        q (Tensor): queries with shape (batch_size, n_heads, q_len, d_head)
        k (Tensor): keys with shape (batch_size, n_kv_heads, kv_len, d_head), q_len <= kv_len
        v (Tensor): values with shape (batch_size, n_kv_heads, kv_len, d_head)
        mask (Tensor, optional): boolean, True = may attend, broadcastable to
            (batch_size, n_heads, q_len, kv_len). Replaces the causal mask. A query
            with no allowed key gets NaN (softmax of all -inf), as written out by hand.
    Returns:
        Tensor: shape (batch_size, n_heads, q_len, d_head), in the dtype of q.

    The queries are the *last* q_len positions, so query i attends to keys
    0 .. kv_len - q_len + i (a bottom-right aligned mask: what decoding with a
    KV cache needs).
    """
    scale = k.shape[-1] ** -0.5
    q_len = q.shape[-2]
    kv_len = k.shape[-2]
    heads_per_kv_head = q.shape[1] // k.shape[1]  # GQA: n_heads // n_kv_heads

    diagonal = kv_len - q_len
    causal_mask = torch.tril(
        torch.ones(q_len, kv_len, device=q.device, dtype=torch.bool), diagonal=diagonal
    )
    if mask is not None:
        causal_mask = mask

    # `repeat_interleave` generates a copy of the tensor. We can optimize this by using
    # an appropriate view to broadcast the k and v over the q:
    # Reshape k & v: (batch_size, n_kv_heads, kv_len, d_head) -> (batch_size, n_kv_heads, 1, kv_len, d_head)
    # Reshape q: (batch_size, n_heads, q_len, d_head) -> (batch_size, n_kv_heads, heads_per_kv_head, q_len, d_head)
    k = torch.repeat_interleave(k, heads_per_kv_head, dim=1)
    v = torch.repeat_interleave(v, heads_per_kv_head, dim=1)
    scores = q @ k.transpose(-1, -2) * scale
    scores.masked_fill_(~causal_mask, float("-inf"))
    weights = scores.float().softmax(dim=-1).to(q.dtype)
    return weights @ v


def generator() -> torch.Generator:
    return torch.Generator().manual_seed(SEED)


def padded_causal_mask(pad_lengths: Tensor) -> Tensor:
    """(batch,) left-pad lengths -> (batch, 1, SEQ, SEQ) causal mask that also hides pad keys."""
    pos = torch.arange(SEQ)
    causal = pos[None, :] <= pos[:, None]
    real_key = pos[None, :] >= pad_lengths[:, None]
    return (causal[None] & real_key[:, None, :])[:, None]


@pytest.fixture(params=[1, 2, N_HEADS], ids=["mqa", "gqa", "mha"])
def n_kv_heads(request: pytest.FixtureRequest) -> int:
    return request.param


@pytest.fixture
def qkv(n_kv_heads: int) -> tuple[Tensor, Tensor, Tensor]:
    g = generator()
    q = torch.randn(BATCH, N_HEADS, SEQ, D_HEAD, generator=g)
    k, v = torch.randn(2, BATCH, n_kv_heads, SEQ, D_HEAD, generator=g)
    return q, k, v


@pytest.fixture
def attn(n_kv_heads: int) -> CausalSelfAttention:
    torch.manual_seed(SEED)
    return CausalSelfAttention(D_MODEL, N_HEADS, RoPE(), n_kv_heads=n_kv_heads)


@pytest.fixture
def x() -> Tensor:
    return torch.randn(BATCH, SEQ, D_MODEL, generator=generator())


class TestReference:
    def test_matches_sdpa_when_queries_and_keys_have_the_same_length(
        self, qkv: tuple[Tensor, Tensor, Tensor]
    ) -> None:
        q, k, v = qkv
        expected = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        torch.testing.assert_close(reference_attention(q, k, v), expected)

    def test_query_head_h_uses_kv_head_h_floordiv_group_size(
        self, qkv: tuple[Tensor, Tensor, Tensor], n_kv_heads: int
    ) -> None:
        # contiguous groups (SDPA's convention): heads 0..g-1 share kv head 0, and so on
        q, k, v = qkv
        kv_head = [h // (N_HEADS // n_kv_heads) for h in range(N_HEADS)]
        expected = reference_attention(q, k[:, kv_head], v[:, kv_head])  # plain MHA
        torch.testing.assert_close(reference_attention(q, k, v), expected)

    def test_first_query_copies_the_first_value_of_its_kv_head(
        self, qkv: tuple[Tensor, Tensor, Tensor], n_kv_heads: int
    ) -> None:
        q, k, v = qkv
        out = reference_attention(q, k, v)
        for h in range(N_HEADS):
            kv_head = h // (N_HEADS // n_kv_heads)
            torch.testing.assert_close(out[:, h, 0], v[:, kv_head, 0])

    def test_one_query_against_a_prefix_matches_that_row(
        self, qkv: tuple[Tensor, Tensor, Tensor]
    ) -> None:
        # decoding step t: one new query, keys/values for positions 0..t
        q, k, v = qkv
        full = reference_attention(q, k, v)
        for t in range(SEQ):
            step = reference_attention(q[..., t : t + 1, :], k[..., : t + 1, :], v[..., : t + 1, :])
            torch.testing.assert_close(step, full[..., t : t + 1, :])

    def test_bf16_inputs_give_bf16_outputs_close_to_fp32(
        self, qkv: tuple[Tensor, Tensor, Tensor]
    ) -> None:
        q, k, v = qkv
        out = reference_attention(q.bfloat16(), k.bfloat16(), v.bfloat16())
        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(out.float(), reference_attention(q, k, v), atol=3e-2, rtol=3e-2)


class TestModule:
    def test_output_has_the_input_shape(self, attn: CausalSelfAttention, x: Tensor) -> None:
        assert attn(x).shape == x.shape

    def test_projections_are_bias_free_with_kv_width_n_kv_heads_times_d_head(
        self, attn: CausalSelfAttention, n_kv_heads: int
    ) -> None:
        kv_dim = n_kv_heads * D_HEAD
        shapes = {name: tuple(p.shape) for name, p in attn.named_parameters()}
        assert shapes == {
            "w_q.weight": (D_MODEL, D_MODEL),
            "w_k.weight": (kv_dim, D_MODEL),
            "w_v.weight": (kv_dim, D_MODEL),
            "w_o.weight": (D_MODEL, D_MODEL),
        }

    def test_defaults_to_one_kv_head_per_query_head(self) -> None:
        attn = CausalSelfAttention(D_MODEL, N_HEADS, RoPE())
        assert attn.w_k.weight.shape == attn.w_v.weight.shape == (D_MODEL, D_MODEL)

    def test_matches_the_reference(
        self, attn: CausalSelfAttention, x: Tensor, n_kv_heads: int
    ) -> None:
        def heads(t: Tensor, n: int) -> Tensor:
            return t.view(BATCH, SEQ, n, D_HEAD).transpose(1, 2)

        positions = torch.arange(SEQ)
        q = attn.rope(heads(attn.w_q(x), N_HEADS), positions)
        k = attn.rope(heads(attn.w_k(x), n_kv_heads), positions)
        v = heads(attn.w_v(x), n_kv_heads)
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

    def test_attn_mask_matches_the_reference_with_that_mask(
        self, attn: CausalSelfAttention, x: Tensor, n_kv_heads: int
    ) -> None:
        # row 1 is left-padded by 3: its first 3 keys are hidden from every query
        def heads(t: Tensor, n: int) -> Tensor:
            return t.view(BATCH, SEQ, n, D_HEAD).transpose(1, 2)

        mask = padded_causal_mask(torch.tensor([0, 3]))
        positions = torch.arange(SEQ)
        q = attn.rope(heads(attn.w_q(x), N_HEADS), positions)
        k = attn.rope(heads(attn.w_k(x), n_kv_heads), positions)
        v = heads(attn.w_v(x), n_kv_heads)
        expected = attn.w_o(reference_attention(q, k, v, mask).transpose(1, 2).flatten(-2))
        out = attn(x, positions, attn_mask=mask)
        torch.testing.assert_close(out[0], expected[0])
        torch.testing.assert_close(out[1, 3:], expected[1, 3:])  # rows with at least one key

    def test_masked_keys_do_not_affect_the_output(
        self, attn: CausalSelfAttention, x: Tensor
    ) -> None:
        mask = padded_causal_mask(torch.tensor([2, 2]))
        changed = x.clone()
        changed[:, :2] = torch.randn(BATCH, 2, D_MODEL, generator=generator())
        out, out_changed = attn(x, attn_mask=mask), attn(changed, attn_mask=mask)
        torch.testing.assert_close(out_changed[:, 2:], out[:, 2:])

    @pytest.mark.parametrize("shift", [1, 37])
    def test_shifting_every_position_does_not_change_the_output(
        self, attn: CausalSelfAttention, x: Tensor, shift: int
    ) -> None:
        # RoPE makes scores depend only on relative positions, and v is not rotated
        positions = torch.arange(SEQ)
        torch.testing.assert_close(
            attn(x, positions + shift), attn(x, positions), atol=1e-5, rtol=1e-4
        )
