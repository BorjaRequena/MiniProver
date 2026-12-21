"""Tests for token log-prob alignment, entropy, and completion masking."""

from __future__ import annotations

import math

import pytest
import torch

from miniprover.generation import generate, left_pad
from miniprover.model import ModelConfig, Transformer
from miniprover.rl.logprobs import completion_mask, sequence_logprobs_and_entropy


class TestCompletionMask:
    def test_includes_first_eos_and_masks_prompt_and_trailing_eos(self) -> None:
        eos = 9
        # prompt_len = 3 -> prompt targets occupy indices 0, 1 (both False).
        # row 0: gen = [4, 5, eos, eos] -> active [True, True, True, False]
        # row 1: gen = [eos, eos, eos, eos] -> active [True, False, False, False]
        # row 2: gen = [4, 5, 6, 7] (truncated, no eos) -> active [True, True, True, True]
        tokens = torch.tensor(
            [
                [0, 1, 2, 4, 5, eos, eos],
                [1, 2, 3, eos, eos, eos, eos],
                [1, 2, 3, 4, 5, 6, 7],
            ]
        )
        mask = completion_mask(tokens, prompt_len=3, eos_id=eos)
        expected = torch.tensor(
            [
                [False, False, True, True, True, False],
                [False, False, True, False, False, False],
                [False, False, True, True, True, True],
            ]
        )
        assert mask.dtype == torch.bool
        assert torch.equal(mask, expected)

    def test_zero_generated_tokens_returns_all_false(self) -> None:
        tokens = torch.tensor([[1, 2, 3]])
        mask = completion_mask(tokens, prompt_len=3, eos_id=9)
        assert mask.shape == (1, 2)
        assert not mask.any()


class TestSequenceLogprobsAndEntropy:
    def test_alignment_temperature_and_entropy_values(self) -> None:
        # Vocab = 4, L = 3 -> 2 target positions.
        # Position 0: uniform logits -> logprob = -log(4), entropy = log(4)
        # Position 1: peaked logits -> near-zero entropy, temperature=2 softens it
        logits = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0, 4.0]]])
        tokens = torch.tensor([[3, 2, 0]])  # targets = [2, 0]

        lp_t1, ent_t1 = sequence_logprobs_and_entropy(logits, tokens, temperature=1.0)
        assert lp_t1.shape == (1, 2)
        assert ent_t1.shape == (1, 2)
        assert lp_t1[0, 0].item() == pytest.approx(-math.log(4))
        assert ent_t1[0, 0].item() == pytest.approx(math.log(4))
        assert ent_t1[0, 1].item() < 0.01

        lp_t2, ent_t2 = sequence_logprobs_and_entropy(logits, tokens, temperature=2.0)
        assert ent_t2[0, 1].item() > ent_t1[0, 1].item()
        expected_lp_pos1 = torch.log_softmax(logits[0, 1] / 2.0, dim=-1)[0].item()
        assert lp_t2[0, 1].item() == pytest.approx(expected_lp_pos1)

    def test_full_forward_with_pad_lengths_matches_unpadded_single_sequence(self) -> None:
        # Critical RL invariant: scoring a left-padded rollout batch with pad_lengths
        # must produce identical completion logprobs to running each sequence unpadded.
        torch.manual_seed(0)
        cfg = ModelConfig(
            vocab_size=16, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2, max_seq_len=32
        )
        model = Transformer(cfg).eval()
        raw_prompts = [[1, 2, 3], [1, 4, 5, 6, 7]]
        padded, pad_lengths = left_pad(raw_prompts, pad_id=0)
        prompt_len = padded.shape[1]

        gen = generate(
            model,
            padded,
            max_new_tokens=5,
            pad_lengths=pad_lengths,
            temperature=0.8,
            eos_id=15,
            generator=torch.Generator().manual_seed(42),
        )
        mask = completion_mask(gen, prompt_len=prompt_len, eos_id=15)

        with torch.no_grad():
            batched_lp, batched_ent = sequence_logprobs_and_entropy(
                model(gen, pad_lengths=pad_lengths), gen, temperature=0.8
            )
            # Compare row 0 (which had 2 left-pad tokens) against its unpadded sequence.
            unpadded_row0 = gen[0, pad_lengths[0].item() :].unsqueeze(0)
            solo_lp, solo_ent = sequence_logprobs_and_entropy(
                model(unpadded_row0), unpadded_row0, temperature=0.8
            )

        offset = int(pad_lengths[0].item())
        active_gen_len = int(mask[0, prompt_len - 1 :].sum().item())
        assert active_gen_len >= 1
        torch.testing.assert_close(
            batched_lp[0, prompt_len - 1 : prompt_len - 1 + active_gen_len],
            solo_lp[0, prompt_len - 1 - offset : prompt_len - 1 - offset + active_gen_len],
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            batched_ent[0, prompt_len - 1 : prompt_len - 1 + active_gen_len],
            solo_ent[0, prompt_len - 1 - offset : prompt_len - 1 - offset + active_gen_len],
            atol=1e-5,
            rtol=1e-5,
        )
