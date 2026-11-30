"""RoPE tested by its defining properties: rotations of adjacent pairs, by angles
position · base^(-2i/d), so that q·k depends only on the relative position."""

import math

import pytest
import torch
from torch import Tensor

from miniprover.model.layers import RoPE

BATCH, HEADS, SEQ, D_HEAD = 2, 3, 7, 16  # SEQ != HEADS, so a broadcast over the wrong axis fails
BASE = 10_000.0
SEED = 0


def generator() -> torch.Generator:
    return torch.Generator().manual_seed(SEED)


def make_rope() -> RoPE:
    return RoPE(BASE)


@pytest.fixture
def rope() -> RoPE:
    return make_rope()


@pytest.fixture
def x() -> Tensor:
    return torch.randn(BATCH, HEADS, SEQ, D_HEAD, generator=generator())


def pairs(x: Tensor) -> Tensor:
    return x.unflatten(-1, (-1, 2))


class TestRotation:
    def test_position_zero_is_the_identity(self, rope: RoPE, x: Tensor) -> None:
        torch.testing.assert_close(rope(x, torch.zeros(SEQ, dtype=torch.long)), x)

    def test_preserves_the_norm_of_every_pair(self, rope: RoPE, x: Tensor) -> None:
        out = rope(x, torch.arange(SEQ) * 50)
        torch.testing.assert_close(pairs(out).norm(dim=-1), pairs(x).norm(dim=-1))

    @pytest.mark.parametrize(
        ("pair", "position"),
        [(0, 1), (0, 300), (D_HEAD // 2 - 1, 1), (D_HEAD // 2 - 1, 300)],
    )
    def test_rotates_adjacent_pairs_by_position_times_frequency(
        self, rope: RoPE, pair: int, position: int
    ) -> None:
        # unit vector along the first coordinate of `pair` rotates to (cos φ, sin φ)
        x = torch.zeros(1, 1, 1, D_HEAD)
        x[..., 2 * pair] = 1.0
        angle = position * BASE ** (-2 * pair / D_HEAD)
        expected = torch.zeros_like(x)
        expected[..., 2 * pair] = math.cos(angle)
        expected[..., 2 * pair + 1] = math.sin(angle)
        torch.testing.assert_close(rope(x, torch.tensor([position])), expected)


class TestRelativePosition:
    @pytest.mark.parametrize("shift", [1, 17, 400])
    def test_scores_depend_only_on_the_distance(self, rope: RoPE, shift: int) -> None:
        q, k = torch.randn(2, 1, 1, 1, D_HEAD, generator=generator())
        m, n = torch.tensor([3]), torch.tensor([10])
        score = (rope(q, m) * rope(k, n)).sum()
        shifted = (rope(q, m + shift) * rope(k, n + shift)).sum()
        torch.testing.assert_close(shifted, score)


class TestPositions:
    def test_one_token_at_position_m_matches_the_full_sequence(self, rope: RoPE, x: Tensor) -> None:
        full = rope(x, torch.arange(SEQ))
        for m in range(SEQ):
            torch.testing.assert_close(
                rope(x[:, :, m : m + 1], torch.tensor([m])), full[:, :, m : m + 1]
            )

    def test_defaults_to_positions_from_zero(self, rope: RoPE, x: Tensor) -> None:
        torch.testing.assert_close(rope(x), rope(x, torch.arange(SEQ)))

    def test_per_sequence_positions(self, rope: RoPE, x: Tensor) -> None:
        # (batch, seq) positions: each row gets its own offset, as in batched decoding
        offsets = torch.tensor([0, 5])
        positions = offsets[:, None] + torch.arange(SEQ)
        out = rope(x, positions)
        for b in range(BATCH):
            torch.testing.assert_close(out[b : b + 1], rope(x[b : b + 1], positions[b]))


class TestNumerics:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_preserves_shape_and_dtype(self, rope: RoPE, x: Tensor, dtype: torch.dtype) -> None:
        out = rope(x.to(dtype))
        assert out.shape == x.shape
        assert out.dtype == dtype

    def test_casting_the_module_does_not_change_the_result(self, x: Tensor) -> None:
        # a parameter-free layer must compute the same thing after model.to(bf16)
        positions = torch.arange(SEQ) * 70
        x_bf16 = x.to(torch.bfloat16)
        reference = make_rope()(x_bf16, positions)
        cast = make_rope().to(torch.bfloat16)(x_bf16, positions)
        assert torch.equal(cast, reference)
