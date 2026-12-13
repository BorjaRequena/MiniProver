"""Cross-entropy loss: the mean over trained target tokens (not over rows), computed
in fp32 whatever the logits' dtype, with masked positions contributing neither loss
nor gradient. Expected values come from `per_token_loss`, an fp32 oracle."""

import math

import pytest
import torch
import torch.nn.functional as F

from miniprover.training.loss import cross_entropy_loss

B, T, V = 3, 7, 11
PROMPT_LEN = 4  # SFT-style rows: a prompt that is not trained on, then the completion


def make_inputs(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn(B, T, V, generator=gen)
    targets = torch.randint(0, V, (B, T), generator=gen)
    return logits, targets


def per_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """(B, T) cross-entropy, computed in fp32: the oracle."""
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
    ).reshape(targets.shape)


class TestWithoutMask:
    def test_uniform_logits_give_log_vocab_size(self) -> None:
        # every token has probability 1/V, so each position costs -log(1/V) = log(V)
        loss = cross_entropy_loss(torch.zeros(B, T, V), torch.randint(0, V, (B, T)))
        assert loss.item() == pytest.approx(math.log(V))

    def test_matches_mean_cross_entropy_over_all_tokens(self) -> None:
        logits, targets = make_inputs()
        torch.testing.assert_close(
            cross_entropy_loss(logits, targets), per_token_loss(logits, targets).mean()
        )

    def test_accepts_non_contiguous_targets(self) -> None:
        logits, targets = make_inputs()
        transposed = targets.T.contiguous().T  # same values, column-major strides
        assert not transposed.is_contiguous()
        torch.testing.assert_close(
            cross_entropy_loss(logits, transposed), cross_entropy_loss(logits, targets)
        )

    def test_bf16_logits_give_an_fp32_scalar_computed_in_fp32(self) -> None:
        logits, targets = make_inputs()
        logits = (logits * 8).bfloat16()  # sharp logits make bf16 log-softmax visibly lossy
        loss = cross_entropy_loss(logits, targets)
        assert loss.dtype == torch.float32
        assert loss.shape == ()
        torch.testing.assert_close(loss, per_token_loss(logits, targets).mean())


class TestWithMask:
    def test_averages_over_trained_tokens_not_over_rows(self) -> None:
        logits, targets = make_inputs()
        mask = torch.zeros(B, T, dtype=torch.bool)
        mask[0, :1] = True  # rows train on 1, 3 and 7 tokens
        mask[1, 2:5] = True
        mask[2, :] = True
        per_token = per_token_loss(logits, targets)
        expected = per_token[mask].sum() / mask.sum()
        torch.testing.assert_close(cross_entropy_loss(logits, targets, mask), expected)

    @pytest.mark.parametrize("dtype", [torch.long, torch.uint8, torch.float32])
    def test_a_mask_of_zeros_and_ones_matches_the_bool_mask(self, dtype: torch.dtype) -> None:
        logits, targets = make_inputs()
        mask = torch.zeros(B, T, dtype=torch.bool)
        mask[0, 1:] = True  # rows of different lengths catch integer (gather) indexing
        mask[1, T // 2 :] = True
        expected = cross_entropy_loss(logits, targets, mask)
        torch.testing.assert_close(cross_entropy_loss(logits, targets, mask.to(dtype)), expected)

    def test_masked_positions_do_not_affect_the_loss_or_get_gradient(self) -> None:
        logits, targets = make_inputs()
        mask = torch.zeros(B, T, dtype=torch.bool)
        mask[:, PROMPT_LEN:] = True

        other_targets = targets.clone()
        other_targets[:, :PROMPT_LEN] = (targets[:, :PROMPT_LEN] + 1) % V
        logits.requires_grad_(True)
        loss = cross_entropy_loss(logits, targets, mask)
        loss.backward()
        assert logits.grad is not None
        assert torch.all(logits.grad[:, :PROMPT_LEN] == 0)
        assert torch.any(logits.grad[:, PROMPT_LEN:] != 0)
        torch.testing.assert_close(cross_entropy_loss(logits, other_targets, mask), loss)

    def test_all_ones_mask_matches_no_mask(self) -> None:
        logits, targets = make_inputs()
        mask = torch.ones(B, T, dtype=torch.bool)
        torch.testing.assert_close(
            cross_entropy_loss(logits, targets, mask), cross_entropy_loss(logits, targets)
        )

    def test_empty_mask_gives_zero_loss_and_finite_zero_gradient(self) -> None:
        logits, targets = make_inputs()
        logits.requires_grad_(True)
        loss = cross_entropy_loss(logits, targets, torch.zeros(B, T, dtype=torch.bool))
        loss.backward()
        assert loss.item() == 0.0
        assert logits.grad is not None
        assert torch.all(logits.grad == 0)


class TestValidation:
    @pytest.mark.parametrize(
        ("logits_shape", "targets_shape", "mask_shape"),
        [
            pytest.param((B, T, V), (B, T + 1), None, id="targets-length"),
            pytest.param((B, T, V), (B * T,), None, id="flat-targets"),
            pytest.param((B * T, V), (B * T,), None, id="flat-logits"),
            pytest.param((B, T, V), (B, T), (B, T - 1), id="mask-length"),
        ],
    )
    def test_rejects_shapes_that_do_not_agree(
        self,
        logits_shape: tuple[int, ...],
        targets_shape: tuple[int, ...],
        mask_shape: tuple[int, ...] | None,
    ) -> None:
        mask = None if mask_shape is None else torch.ones(mask_shape, dtype=torch.bool)
        with pytest.raises(ValueError, match="shape"):
            cross_entropy_loss(
                torch.zeros(logits_shape), torch.zeros(targets_shape, dtype=torch.long), mask
            )
