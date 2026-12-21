"""GRPO primitives: group-relative advantages (GRPO & Dr. GRPO) and clipped
policy-gradient loss (PPO-clip, DAPO Clip-Higher, token vs sequence reduction,
Schulman k3 KL penalty, and CISPO)."""

import math

import pytest
import torch

from miniprover.rl.grpo import group_advantages, grpo_loss


class TestGroupAdvantages:
    def test_zero_mean_and_unit_std_per_prompt(self) -> None:
        rewards = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
        adv = group_advantages(rewards, normalize_std=True)
        assert adv.shape == rewards.shape
        assert adv.dtype == torch.float32
        torch.testing.assert_close(adv.mean(dim=-1), torch.zeros(2), atol=1e-6, rtol=0)
        torch.testing.assert_close(
            adv.std(dim=-1, unbiased=False), torch.ones(2), atol=1e-6, rtol=0
        )

    def test_dr_grpo_omits_std_division(self) -> None:
        # Prompt 0 has lower variance (1/4 pass) than prompt 1 (2/4 pass):
        # vanilla GRPO scales prompt 0 up relative to prompt 1, Dr. GRPO does not.
        rewards = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
        adv = group_advantages(rewards, normalize_std=False)
        expected = torch.tensor([[0.75, -0.25, -0.25, -0.25], [0.5, 0.5, -0.5, -0.5]])
        torch.testing.assert_close(adv, expected)

    def test_all_equal_group_gets_exact_zeros_without_nan(self) -> None:
        rewards = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
        adv = group_advantages(rewards, normalize_std=True)
        assert torch.isfinite(adv).all()
        torch.testing.assert_close(adv, torch.zeros_like(rewards))

    def test_rejects_non_2d_or_empty_rewards(self) -> None:
        with pytest.raises(ValueError, match="2-D"):
            group_advantages(torch.tensor([1.0, 0.0]))
        with pytest.raises(ValueError, match="2-D"):
            group_advantages(torch.empty(2, 0))


class TestGRPOLoss:
    def test_on_policy_gradient_is_minus_advantage_over_active_tokens(self) -> None:
        logprobs = torch.tensor([[-1.0, -2.0, -0.5], [-0.3, -1.2, -0.7]], requires_grad=True)
        old = logprobs.detach().clone()
        adv = torch.tensor([1.5, -0.5])
        mask = torch.tensor([[True, True, False], [True, False, False]])

        stats = grpo_loss(logprobs, old, adv, mask, loss_type="token")
        stats.loss.backward()

        assert stats.clip_frac.item() == 0.0
        assert stats.kl.item() == 0.0
        assert logprobs.grad is not None
        # 3 active tokens total: grad wrt logprob_ij is -A_i / 3 on active, 0 on masked
        expected_grad = torch.tensor([[-1.5 / 3, -1.5 / 3, 0.0], [0.5 / 3, 0.0, 0.0]])
        torch.testing.assert_close(logprobs.grad, expected_grad)

    def test_pessimistic_clip_zeros_gradient_only_on_the_beneficial_side(self) -> None:
        # Positive advantage:
        #   token 0: ratio = 1.5 > 1.2 -> clipped (beneficial side), grad must be 0
        #   token 1: ratio = 0.5 < 0.8 -> NOT clipped (pessimistic min keeps 0.5 * A < 0.8 * A), grad != 0
        old = torch.zeros(1, 2)
        logprobs = torch.tensor([[math.log(1.5), math.log(0.5)]], requires_grad=True)
        adv = torch.tensor([1.0])
        mask = torch.ones(1, 2, dtype=torch.bool)

        stats = grpo_loss(logprobs, old, adv, mask, clip_low=0.2, clip_high=0.2)
        stats.loss.backward()
        assert logprobs.grad is not None
        assert logprobs.grad[0, 0].item() == 0.0
        assert logprobs.grad[0, 1].item() == pytest.approx(-0.5 / 2, rel=1e-5)
        assert stats.clip_frac.item() == pytest.approx(0.5)

        # Mirror check for negative advantage:
        #   token 0: ratio = 0.5 < 0.8 -> clipped (beneficial side for A < 0), grad must be 0
        #   token 1: ratio = 1.5 > 1.2 -> NOT clipped (pessimistic min keeps 1.5 * (-1) < 1.2 * (-1)), grad != 0
        logprobs_neg = torch.tensor([[math.log(0.5), math.log(1.5)]], requires_grad=True)
        stats_neg = grpo_loss(
            logprobs_neg, old, torch.tensor([-1.0]), mask, clip_low=0.2, clip_high=0.2
        )
        stats_neg.loss.backward()
        assert logprobs_neg.grad is not None
        assert logprobs_neg.grad[0, 0].item() == 0.0
        assert logprobs_neg.grad[0, 1].item() == pytest.approx(1.5 / 2, rel=1e-5)
        assert stats_neg.clip_frac.item() == pytest.approx(0.5)

    def test_clip_higher_keeps_gradient_alive_between_clip_low_and_clip_high(self) -> None:
        old = torch.zeros(1, 1)
        adv = torch.tensor([1.0])
        mask = torch.ones(1, 1, dtype=torch.bool)

        # ratio = 1.25 is clipped under symmetric 0.2, but unclipped under clip_high=0.28
        lp_sym = torch.tensor([[math.log(1.25)]], requires_grad=True)
        grpo_loss(lp_sym, old, adv, mask, clip_low=0.2, clip_high=0.2).loss.backward()
        assert lp_sym.grad is not None
        assert lp_sym.grad.item() == 0.0

        lp_hi = torch.tensor([[math.log(1.25)]], requires_grad=True)
        stats = grpo_loss(lp_hi, old, adv, mask, clip_low=0.2, clip_high=0.28)
        stats.loss.backward()
        assert lp_hi.grad is not None
        assert lp_hi.grad.item() == pytest.approx(-1.25, rel=1e-5)
        assert stats.clip_frac.item() == 0.0

    def test_token_level_vs_sequence_level_reduction(self) -> None:
        # Row 0: 2 active tokens with A = +1 (loss -1 per token)
        # Row 1: 6 active tokens with A = -1 (loss +1 per token)
        # Token-level mean: (2*(-1) + 6*(+1)) / 8 = +0.5
        # Sequence-level mean: ((-1) + (+1)) / 2 = 0.0
        logprobs = torch.zeros(2, 6)
        old = torch.zeros(2, 6)
        adv = torch.tensor([1.0, -1.0])
        mask = torch.tensor(
            [[True, True, False, False, False, False], [True, True, True, True, True, True]]
        )

        tok = grpo_loss(logprobs, old, adv, mask, loss_type="token")
        seq = grpo_loss(logprobs, old, adv, mask, loss_type="sequence")
        assert tok.policy_loss.item() == pytest.approx(0.5)
        assert seq.policy_loss.item() == pytest.approx(0.0)

    def test_k3_kl_is_non_negative_zero_at_ref_and_matches_formula(self) -> None:
        old = torch.zeros(1, 3)
        adv = torch.zeros(1)
        mask = torch.ones(1, 3, dtype=torch.bool)
        ref = torch.tensor([[-1.0, -1.0, -1.0]])

        same = grpo_loss(ref.clone(), old, adv, mask, ref_logprobs=ref, kl_coef=0.1)
        assert same.kl.item() == pytest.approx(0.0, abs=1e-7)

        # Test both curr > ref and curr < ref: k3 must be strictly positive on both sides
        curr = torch.tensor([[-0.5, -1.5, -1.0]], requires_grad=True)
        stats = grpo_loss(curr, old, adv, mask, ref_logprobs=ref, kl_coef=0.1)
        expected_k3 = ((math.exp(-0.5) - (-0.5) - 1.0) + (math.exp(0.5) - 0.5 - 1.0) + 0.0) / 3.0
        assert stats.kl.item() == pytest.approx(expected_k3, rel=1e-5)
        assert stats.loss.item() == pytest.approx(0.1 * expected_k3, rel=1e-5)
        stats.loss.backward()
        assert curr.grad is not None
        # d/d(curr) [exp(ref - curr) - (ref - curr) - 1] = 1 - exp(ref - curr)
        expected_grad = (0.1 / 3.0) * torch.tensor(
            [[1.0 - math.exp(-0.5), 1.0 - math.exp(0.5), 0.0]]
        )
        torch.testing.assert_close(curr.grad, expected_grad)

    def test_cispo_preserves_bounded_gradient_on_clipped_tokens(self) -> None:
        # With ratio = 2.0 > 1 + 0.2 and A = +1:
        #   PPO-clip kills the gradient to 0
        #   CISPO keeps grad = -1.2 * A (from stop_grad(clip(ratio)) * A * logprob)
        # Non-zero logprobs + an unclipped token (ratio = 1.1) also verify stop_grad on
        # the ratio: forgetting .detach() adds an extra r * logprob term via product rule.
        old = torch.tensor([[-1.0, -1.0]])
        logprobs = torch.tensor([[-1.0 + math.log(2.0), -1.0 + math.log(1.1)]], requires_grad=True)
        adv = torch.tensor([1.0])
        mask = torch.ones(1, 2, dtype=torch.bool)

        stats = grpo_loss(logprobs, old, adv, mask, clip_low=0.2, clip_high=0.2, use_cispo=True)
        stats.loss.backward()
        assert logprobs.grad is not None
        assert stats.clip_frac.item() == pytest.approx(0.5)
        torch.testing.assert_close(logprobs.grad, torch.tensor([[-1.2 / 2, -1.1 / 2]]))

    def test_empty_mask_gives_zero_loss_and_finite_zero_gradient(self) -> None:
        logprobs = torch.tensor([[-1.0, -2.0]], requires_grad=True)
        old = logprobs.detach().clone()
        stats = grpo_loss(
            logprobs,
            old,
            torch.tensor([1.0]),
            torch.zeros(1, 2, dtype=torch.bool),
            ref_logprobs=old,
            kl_coef=0.1,
        )
        stats.loss.backward()
        assert stats.loss.item() == 0.0
        assert stats.clip_frac.item() == 0.0
        assert logprobs.grad is not None
        assert torch.all(logprobs.grad == 0)

    def test_rejects_mismatched_shapes_and_unknown_loss_type(self) -> None:
        lp = torch.zeros(2, 4)
        mask = torch.ones(2, 4, dtype=torch.bool)
        adv = torch.zeros(2)
        with pytest.raises(ValueError, match="old_logprobs"):
            grpo_loss(lp, torch.zeros(2, 3), adv, mask)
        with pytest.raises(ValueError, match="advantages"):
            grpo_loss(lp, lp, torch.zeros(3), mask)
        with pytest.raises(ValueError, match="mask"):
            grpo_loss(lp, lp, adv, torch.ones(2, 3, dtype=torch.bool))
        with pytest.raises(ValueError, match="ref_logprobs"):
            grpo_loss(lp, lp, adv, mask, ref_logprobs=torch.zeros(2, 3))
