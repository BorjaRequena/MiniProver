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
from miniprover.training.batch import Batch, sample_batch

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
