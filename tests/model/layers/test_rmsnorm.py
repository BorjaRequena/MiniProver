"""RMSNorm tested by its properties, not against another implementation.

With a unit gain, "output has RMS 1" plus "output points along the input"
pins the function down to x / rms(x); the other tests cover the gain, the
normalized axis and numerics.
"""

import math

import pytest
import torch
from torch import Tensor

from miniprover.model.layers import RMSNorm

BATCH, HEADS, SEQ, DIM = 2, 3, 5, 16
SEED = 0
INPUT_RMS = 3.0  # off unit scale, so a missing normalization is visible
# Per-position rescaling range: the low end keeps E[x²] far above eps, so the
# output is scale-invariant to within float32 tolerance.
MIN_SCALE, MAX_SCALE = 0.5, 1e3
FP16 = torch.finfo(torch.float16)


def rms(x: Tensor) -> Tensor:
    return x.float().pow(2).mean(-1).sqrt()


def generator() -> torch.Generator:
    return torch.Generator().manual_seed(SEED)


@pytest.fixture
def x() -> Tensor:
    return INPUT_RMS * torch.randn(BATCH, SEQ, DIM, generator=generator())


class TestNormalization:
    def test_output_has_unit_rms(self, x: Tensor) -> None:
        out_rms = rms(RMSNorm(DIM)(x))
        torch.testing.assert_close(out_rms, torch.ones_like(out_rms))

    def test_output_points_along_the_input(self, x: Tensor) -> None:
        cos = torch.cosine_similarity(RMSNorm(DIM)(x), x, dim=-1)
        torch.testing.assert_close(cos, torch.ones_like(cos))

    def test_each_position_is_invariant_to_its_own_scale(self, x: Tensor) -> None:
        # a different factor per position: fails if the norm reduces over the wrong axis
        scales = torch.logspace(math.log10(MIN_SCALE), math.log10(MAX_SCALE), BATCH * SEQ)
        norm = RMSNorm(DIM)
        torch.testing.assert_close(norm(scales.view(BATCH, SEQ, 1) * x), norm(x))

    @pytest.mark.parametrize("leading", [(), (BATCH,), (BATCH, SEQ), (BATCH, HEADS, SEQ)])
    def test_accepts_any_leading_dimensions(self, leading: tuple[int, ...]) -> None:
        shape = (*leading, DIM)
        assert RMSNorm(DIM)(torch.randn(shape, generator=generator())).shape == shape


class TestGain:
    def test_is_a_single_parameter_initialized_to_ones(self) -> None:
        params = list(RMSNorm(DIM).parameters())
        assert len(params) == 1  # no bias
        assert params[0].shape == (DIM,)
        assert torch.equal(params[0], torch.ones(DIM))

    def test_scales_each_channel(self, x: Tensor) -> None:
        norm = RMSNorm(DIM)
        unit = norm(x)
        gain = torch.randn(DIM, generator=generator())
        with torch.no_grad():
            next(norm.parameters()).copy_(gain)
        torch.testing.assert_close(norm(x), gain * unit)


class TestNumerics:
    def test_zero_input_has_finite_gradients(self, x: Tensor) -> None:
        norm = RMSNorm(DIM)
        zeros = torch.zeros_like(x, requires_grad=True)
        out = norm(zeros)
        out.sum().backward()
        assert torch.equal(out, torch.zeros_like(out))
        assert zeros.grad is not None
        assert torch.isfinite(zeros.grad).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in norm.parameters())

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_preserves_dtype(self, x: Tensor, dtype: torch.dtype) -> None:
        norm = RMSNorm(DIM).to(dtype)
        assert norm(x.to(dtype)).dtype == dtype

    def test_fp16_activations_whose_squares_overflow(self, x: Tensor) -> None:
        large = x * (2 * math.sqrt(FP16.max) / rms(x)).unsqueeze(-1)
        assert torch.isinf(large.half() ** 2).any()  # precondition: squaring in fp16 overflows
        out = RMSNorm(DIM).half()(large.half())
        assert torch.isfinite(out).all()
        out_rms = rms(out)
        # each output element is rounded to fp16, so the RMS is exact to fp16 resolution
        torch.testing.assert_close(out_rms, torch.ones_like(out_rms), rtol=FP16.eps, atol=0)
