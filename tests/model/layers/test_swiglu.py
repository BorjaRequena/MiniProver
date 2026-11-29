"""SwiGLU: shapes, parameters, the formula, and that it acts per position."""

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from miniprover.model.layers import SwiGLU

BATCH, SEQ, DIM, HIDDEN = 2, 5, 16, 48
SEED = 0


def generator() -> torch.Generator:
    return torch.Generator().manual_seed(SEED)


@pytest.fixture
def mlp() -> SwiGLU:
    torch.manual_seed(SEED)
    return SwiGLU(DIM, HIDDEN)


@pytest.fixture
def x() -> Tensor:
    return torch.randn(BATCH, SEQ, DIM, generator=generator())


class TestShapes:
    @pytest.mark.parametrize("leading", [(), (BATCH,), (BATCH, SEQ)])
    def test_maps_dim_to_dim_with_any_leading_dimensions(
        self, mlp: SwiGLU, leading: tuple[int, ...]
    ) -> None:
        shape = (*leading, DIM)
        x = torch.randn(shape, generator=generator())
        assert mlp(x).shape == shape

    def test_has_three_bias_free_matrices(self, mlp: SwiGLU) -> None:
        params = list(mlp.parameters())
        assert len(params) == 3
        assert all(p.dim() == 2 for p in params)
        assert sum(p.numel() for p in params) == 3 * DIM * HIDDEN


class TestFunction:
    def test_matches_the_formula(self, mlp: SwiGLU, x: Tensor) -> None:
        w_gate, w_up, w_down = mlp.w_gate.weight, mlp.w_up.weight, mlp.w_down.weight
        expected = (F.silu(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T
        torch.testing.assert_close(mlp(x), expected)

    def test_acts_on_each_position_independently(self, mlp: SwiGLU, x: Tensor) -> None:
        perm = torch.randperm(SEQ, generator=generator())
        torch.testing.assert_close(mlp(x[:, perm]), mlp(x)[:, perm])

    def test_maps_zero_to_zero(self, mlp: SwiGLU) -> None:
        zeros = torch.zeros(BATCH, SEQ, DIM)
        assert torch.equal(mlp(zeros), zeros)

    def test_is_not_homogeneous(self, mlp: SwiGLU, x: Tensor) -> None:
        # degree 1 means no nonlinearity; degree 2 means a gate without the SiLU
        out, out_2x = mlp(x), mlp(2 * x)
        assert not torch.allclose(out_2x, 2 * out)
        assert not torch.allclose(out_2x, 4 * out)
