"""Packed batches: each row is a contiguous window of seq_len + 1 shard tokens,
split into inputs and targets shifted by one; every window that fits is drawn,
seeding is reproducible, and read-only memory-mapped shards are left untouched.

Most tests use a position shard, where the token at index i is i. A row's values
then spell out where it was cut from: the row [5, 6, 7, ...] starts at index 5.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor

from miniprover.data.build import Tokens, load_shard
from miniprover.training.batch import Batch, sample_batch, sample_mixture

BATCH_SIZE, SEQ_LEN = 8, 16
SHARD_LEN = 256  # the longest position shard whose values fit in uint8
SEED = 0


def rng(seed: int = SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


def position_shard(length: int = SHARD_LEN) -> Tokens:
    """A shard whose token at index i is i."""
    return np.arange(length, dtype=np.uint8)


def starts(batch: Batch) -> Tensor:
    """The shard index each row was cut from, read off a position shard."""
    return batch.inputs[:, 0]


class TestBatchLayout:
    def test_inputs_and_targets_are_long_cpu_tensors_of_shape_batch_by_seq_len(self) -> None:
        batch = sample_batch(position_shard(), batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=rng())
        for tensor in (batch.inputs, batch.targets):
            assert tensor.shape == (BATCH_SIZE, SEQ_LEN)
            assert tensor.dtype == torch.long
            assert tensor.device.type == "cpu"

    def test_each_row_of_inputs_is_a_contiguous_slice_of_the_shard(self) -> None:
        batch = sample_batch(position_shard(), batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=rng())
        expected = starts(batch)[:, None] + torch.arange(SEQ_LEN)
        assert torch.equal(batch.inputs, expected)

    def test_targets_are_the_inputs_shifted_left_by_one(self) -> None:
        batch = sample_batch(position_shard(), batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=rng())
        assert torch.equal(batch.targets, batch.inputs + 1)


class TestWindowStarts:
    def test_every_start_whose_window_fits_is_drawn_including_both_ends(self) -> None:
        n_starts = 3  # windows start at 0, 1, 2; one starting at 3 would overrun
        shard = position_shard(SEQ_LEN + n_starts)
        n_rows = 100  # missing one of 3 starts has probability ~1e-17
        batch = sample_batch(shard, batch_size=n_rows, seq_len=SEQ_LEN, rng=rng())
        assert set(starts(batch).tolist()) == set(range(n_starts))

    def test_a_shard_of_exactly_one_window_fills_every_row_with_it(self) -> None:
        shard = position_shard(SEQ_LEN + 1)
        batch = sample_batch(shard, batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=rng())
        assert starts(batch).eq(0).all()

    def test_rows_are_not_all_the_same_window(self) -> None:
        batch = sample_batch(position_shard(), batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=rng())
        assert starts(batch).unique().numel() > 1


class TestSeeding:
    def test_the_same_seed_gives_the_same_batch(self) -> None:
        a = sample_batch(position_shard(), batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=rng())
        b = sample_batch(position_shard(), batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=rng())
        assert torch.equal(starts(a), starts(b))

    def test_consecutive_calls_advance_the_generator(self) -> None:
        generator = rng()
        a = sample_batch(position_shard(), batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=generator)
        b = sample_batch(position_shard(), batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=generator)
        assert not torch.equal(starts(a), starts(b))


class TestInputs:
    @pytest.mark.filterwarnings("error")  # torch warns when it wraps a read-only array
    def test_a_read_only_memory_mapped_shard_is_never_written(self, tmp_path: Path) -> None:
        path = tmp_path / "shard.npy"
        np.save(path, position_shard())
        shard = load_shard(path)
        batch = sample_batch(shard, batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=rng())
        batch.inputs.add_(1)
        batch.targets.add_(1)
        assert np.array_equal(shard, position_shard())

    @pytest.mark.parametrize(
        ("shard", "batch_size", "seq_len", "message"),
        [
            pytest.param(
                position_shard().reshape(2, -1), BATCH_SIZE, SEQ_LEN, "1-D", id="2d-shard"
            ),
            pytest.param(position_shard(), 0, SEQ_LEN, "batch_size", id="no-rows"),
            pytest.param(position_shard(), BATCH_SIZE, 0, "seq_len", id="empty-rows"),
            pytest.param(
                position_shard(SEQ_LEN), BATCH_SIZE, SEQ_LEN, r"seq_len \+ 1", id="shard-too-short"
            ),
        ],
    )
    def test_rejects_arguments_that_cannot_make_a_batch(
        self, shard: Tokens, batch_size: int, seq_len: int, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            sample_batch(shard, batch_size=batch_size, seq_len=seq_len, rng=rng())


def low_shard() -> Tokens:
    """Position shard whose tokens are all < 100."""
    return np.arange(80, dtype=np.uint8)


def high_shard() -> Tokens:
    """Position shard whose tokens are all >= 150, so a row's first token names the shard."""
    return np.arange(150, 230, dtype=np.uint8)


def row_sources(batch: Batch) -> list[str]:
    return ["low" if int(token) < 100 else "high" for token in batch.inputs[:, 0]]


class TestSampleMixture:
    def test_a_one_shard_mixture_matches_sample_batch(self) -> None:
        shard = position_shard()
        mixture = sample_mixture([shard], [1.0], batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=rng())
        plain = sample_batch(shard, batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=rng())
        assert torch.equal(mixture.inputs, plain.inputs)
        assert torch.equal(mixture.targets, plain.targets)

    def test_every_row_is_a_window_from_one_of_the_shards(self) -> None:
        batch = sample_mixture(
            [low_shard(), high_shard()],
            [1.0, 1.0],
            batch_size=BATCH_SIZE,
            seq_len=SEQ_LEN,
            rng=rng(),
        )
        assert batch.inputs.shape == (BATCH_SIZE, SEQ_LEN)
        for row, source in zip(batch.inputs, row_sources(batch), strict=True):
            start = int(row[0])
            expected = torch.arange(start, start + SEQ_LEN)
            assert torch.equal(row, expected)
            assert source in {"low", "high"}

    def test_rows_in_one_batch_can_come_from_different_shards(self) -> None:
        batch = sample_mixture(
            [low_shard(), high_shard()],
            [1.0, 1.0],
            batch_size=64,
            seq_len=SEQ_LEN,
            rng=rng(),
        )
        assert set(row_sources(batch)) == {"low", "high"}

    def test_row_frequencies_follow_the_weights(self) -> None:
        n_rows = 4_000
        batch = sample_mixture(
            [low_shard(), high_shard()],
            [4.0, 1.0],  # relative weights, need not sum to 1
            batch_size=n_rows,
            seq_len=SEQ_LEN,
            rng=rng(),
        )
        low_fraction = row_sources(batch).count("low") / n_rows
        assert low_fraction == pytest.approx(0.8, abs=0.03)

    def test_the_same_seed_gives_the_same_mixture_batch(self) -> None:
        shards = [low_shard(), high_shard()]
        weights = [0.7, 0.3]
        a = sample_mixture(shards, weights, batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=rng())
        b = sample_mixture(shards, weights, batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=rng())
        assert torch.equal(a.inputs, b.inputs)

    @pytest.mark.parametrize(
        ("shards", "weights", "message"),
        [
            pytest.param([low_shard()], [1.0, 1.0], "same length", id="length-mismatch"),
            pytest.param([], [], "at least one", id="empty"),
            pytest.param([low_shard(), high_shard()], [1.0, 0.0], "positive", id="zero-weight"),
        ],
    )
    def test_rejects_an_invalid_mixture(
        self, shards: list[Tokens], weights: list[float], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            sample_mixture(shards, weights, batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=rng())


class TestLossMask:
    def test_mask_is_shifted_together_with_targets(self) -> None:
        # position shard where token i has value i; mark only even positions as trained
        shard = position_shard()
        mask = (np.arange(SHARD_LEN) % 2 == 0).astype(np.uint8)
        batch = sample_batch(shard, batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=rng(), mask=mask)
        assert batch.loss_mask is not None
        assert batch.loss_mask.dtype == torch.bool
        assert batch.loss_mask.shape == (BATCH_SIZE, SEQ_LEN)
        assert torch.equal(batch.loss_mask, batch.targets % 2 == 0)

    def test_rejects_a_mask_whose_shape_differs_from_tokens(self) -> None:
        shard = position_shard()
        bad_mask = np.ones(SHARD_LEN - 1, dtype=np.uint8)
        with pytest.raises(ValueError, match="mask shape"):
            sample_batch(shard, batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=rng(), mask=bad_mask)

    def test_mixture_gives_all_true_rows_to_unmasked_shards(self) -> None:
        low, high = low_shard(), high_shard()
        low_mask = np.zeros(len(low), dtype=np.uint8)  # masked shard: all False
        batch = sample_mixture(
            [low, high],
            [1.0, 1.0],
            batch_size=32,
            seq_len=SEQ_LEN,
            rng=rng(),
            masks=[low_mask, None],
        )
        assert batch.loss_mask is not None
        for row_mask, source in zip(batch.loss_mask, row_sources(batch), strict=True):
            assert bool(row_mask.any()) is (source == "high")
            assert bool(row_mask.all()) is (source == "high")

    def test_mixture_rejects_masks_length_mismatch(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            sample_mixture(
                [low_shard(), high_shard()],
                [1.0, 1.0],
                batch_size=BATCH_SIZE,
                seq_len=SEQ_LEN,
                rng=rng(),
                masks=[None],
            )

    def test_mixture_rejects_non_positive_batch_size(self) -> None:
        with pytest.raises(ValueError, match="batch_size"):
            sample_mixture(
                [low_shard(), high_shard()], [1.0, 1.0], batch_size=0, seq_len=SEQ_LEN, rng=rng()
            )

    def test_batch_to_moves_inputs_targets_and_optional_mask(self) -> None:
        mask = np.ones(SHARD_LEN, dtype=np.uint8)
        batch = sample_batch(
            position_shard(), batch_size=BATCH_SIZE, seq_len=SEQ_LEN, rng=rng(), mask=mask
        )
        moved = batch.to("cpu")
        assert torch.equal(moved.inputs, batch.inputs)
        assert torch.equal(moved.targets, batch.targets)
        assert moved.loss_mask is not None
        assert batch.loss_mask is not None
        assert torch.equal(moved.loss_mask, batch.loss_mask)
