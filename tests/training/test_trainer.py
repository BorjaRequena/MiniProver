"""The trainer: one train_step (lr, forward, loss, backward, clip, update, free the
gradients), and a training loop that logs, evaluates and checkpoints when due and
resumes from its latest checkpoint exactly where it left off.

Loop tests train a tiny model for a few steps on CPU, in fp32, with every
interval read back from the config so expected steps follow from it.
"""

import copy
import dataclasses
import json
import math
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch

from miniprover.data.build import build_shard
from miniprover.model import ModelConfig, Transformer
from miniprover.tasks.rewrite.task import RewriteTask
from miniprover.training.batch import Batch
from miniprover.training.checkpoint import checkpoint_path, load_checkpoint
from miniprover.training.config import (
    DataConfig,
    OptimConfig,
    RunConfig,
    ScheduleConfig,
    TrainConfig,
)
from miniprover.training.loss import cross_entropy_loss
from miniprover.training.optim import build_optimizer
from miniprover.training.trainer import ResumeMismatchError, train, train_step

TINY = ModelConfig(vocab_size=50, d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, max_seq_len=64)
BATCH_SIZE, SEQ_LEN = 4, 16


@pytest.fixture
def model() -> Transformer:
    torch.manual_seed(0)
    return Transformer(TINY)


@pytest.fixture
def batch() -> Batch:
    gen = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, TINY.vocab_size, (BATCH_SIZE, SEQ_LEN + 1), generator=gen)
    return Batch(inputs=tokens[:, :-1].contiguous(), targets=tokens[:, 1:].contiguous())


def adamw(model: Transformer) -> torch.optim.Optimizer:
    return build_optimizer(model, OptimConfig())


def flat_params(model: Transformer) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in model.parameters()])


class TestTrainStep:
    def test_sets_the_learning_rate_on_every_group(self, model: Transformer, batch: Batch) -> None:
        lr = 3e-4
        optimizer = adamw(model)
        train_step(model, optimizer, batch, lr=lr, grad_clip=1.0, amp_dtype=None)
        assert [g["lr"] for g in optimizer.param_groups] == [lr] * len(optimizer.param_groups)

    def test_returns_the_loss_before_the_update(self, model: Transformer, batch: Batch) -> None:
        with torch.no_grad():
            expected = cross_entropy_loss(model(batch.inputs), batch.targets)
        stats = train_step(model, adamw(model), batch, lr=1e-3, grad_clip=1.0, amp_dtype=None)
        torch.testing.assert_close(stats.loss, expected)

    def test_returns_detached_scalars(self, model: Transformer, batch: Batch) -> None:
        stats = train_step(model, adamw(model), batch, lr=1e-3, grad_clip=1.0, amp_dtype=None)
        for value in (stats.loss, stats.grad_norm):
            assert value.shape == ()
            assert not value.requires_grad

    def test_returns_the_gradient_norm_before_clipping(
        self, model: Transformer, batch: Batch
    ) -> None:
        reference = copy.deepcopy(model)
        cross_entropy_loss(reference(batch.inputs), batch.targets).backward()
        grads = [p.grad for p in reference.parameters() if p.grad is not None]
        expected = torch.linalg.vector_norm(
            torch.stack([torch.linalg.vector_norm(g) for g in grads])
        )
        grad_clip = 1e-3
        stats = train_step(model, adamw(model), batch, lr=1e-3, grad_clip=grad_clip, amp_dtype=None)
        assert stats.grad_norm > grad_clip  # the clip was active, and did not change the value
        torch.testing.assert_close(stats.grad_norm, expected)

    def test_clips_the_gradient_before_the_update(self, model: Transformer, batch: Batch) -> None:
        # with plain SGD at lr=1, the update is exactly minus the (clipped) gradient
        grad_clip = 0.5
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        before = flat_params(model)
        train_step(model, optimizer, batch, lr=1.0, grad_clip=grad_clip, amp_dtype=None)
        update = flat_params(model) - before
        assert torch.linalg.vector_norm(update).item() == pytest.approx(grad_clip, rel=1e-4)

    def test_frees_the_gradients(self, model: Transformer, batch: Batch) -> None:
        train_step(model, adamw(model), batch, lr=1e-3, grad_clip=1.0, amp_dtype=None)
        assert all(p.grad is None for p in model.parameters())

    def test_repeated_steps_on_one_batch_at_least_halve_its_loss(
        self, model: Transformer, batch: Batch
    ) -> None:
        optimizer = adamw(model)
        losses = [
            train_step(model, optimizer, batch, lr=3e-3, grad_clip=1.0, amp_dtype=None).loss.item()
            for _ in range(30)
        ]
        assert losses[-1] < losses[0] / 2

    def test_bf16_autocast_keeps_fp32_weights_and_an_fp32_loss(
        self, model: Transformer, batch: Batch
    ) -> None:
        stats = train_step(
            model, adamw(model), batch, lr=1e-3, grad_clip=1.0, amp_dtype=torch.bfloat16
        )
        assert stats.loss.dtype == torch.float32
        assert torch.isfinite(stats.loss)
        assert all(p.dtype == torch.float32 for p in model.parameters())


@pytest.fixture(scope="module")
def shards(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    root = tmp_path_factory.mktemp("shards")
    task = RewriteTask()
    train_path = build_shard(task, "pretrain", 30_000, root / "train", seed=0)
    val_path = build_shard(task, "pretrain", 5_000, root / "val", seed=1)
    return str(train_path), str(val_path)


def config(
    shards: tuple[str, str],
    out_dir: Path,
    *,
    schedule: dict[str, Any] | None = None,
    run: dict[str, Any] | None = None,
    **overrides: Any,
) -> TrainConfig:
    """6 steps on CPU in fp32: log every step, evaluate and checkpoint every 3."""
    schedule_fields = {"total_steps": 6, "warmup_steps": 2, "decay_steps": 2} | (schedule or {})
    run_fields: dict[str, Any] = {
        "out_dir": str(out_dir),
        "device": "cpu",
        "log_every": 1,
        "eval_every": 3,
        "eval_batches": 2,
        "checkpoint_every": 3,
    } | (run or {})
    return TrainConfig(
        model=TINY,
        data=DataConfig(train_shard=shards[0], val_shard=shards[1], batch_size=4, seq_len=32),
        schedule=ScheduleConfig(**schedule_fields),
        run=RunConfig(**run_fields),
        precision="float32",
        **overrides,
    )


def read_log(out_dir: Path) -> list[dict[str, float]]:
    return [json.loads(line) for line in (out_dir / "log.jsonl").read_text().splitlines()]


def steps_with(log: list[dict[str, float]], key: str) -> list[float]:
    return [r["step"] for r in log if key in r]


def every(interval: int, total: int, *, start: int = 0) -> list[int]:
    """The steps after `start` at which an action due every `interval` steps runs."""
    return list(range(start + interval, total + 1, interval))


class TestTrain:
    def test_writes_config_checkpoints_and_log(
        self, shards: tuple[str, str], tmp_path: Path
    ) -> None:
        cfg = config(shards, tmp_path)
        total, run = cfg.schedule.total_steps, cfg.run

        final = train(cfg)

        assert final == checkpoint_path(tmp_path, total)
        assert load_checkpoint(final)["step"] == total
        for step in every(run.checkpoint_every, total):
            assert checkpoint_path(tmp_path, step).exists()
        assert json.loads((tmp_path / "config.json").read_text()) == cfg.to_dict()

        log = read_log(tmp_path)
        assert steps_with(log, "loss") == every(run.log_every, total)
        assert steps_with(log, "val_loss") == [0, *every(run.eval_every, total)]
        last_train = next(r for r in reversed(log) if "loss" in r)
        assert last_train.keys() == {"step", "time", "loss", "grad_norm", "lr", "tok_per_s"}
        assert math.isfinite(last_train["loss"])

    def test_initial_val_loss_is_close_to_log_vocab_size(
        self, shards: tuple[str, str], tmp_path: Path
    ) -> None:
        # at init the model predicts near-uniformly, and uniform predictions cost log(V)
        train(config(shards, tmp_path))
        initial = read_log(tmp_path)[0]
        assert initial["step"] == 0
        assert initial["val_loss"] == pytest.approx(math.log(TINY.vocab_size), abs=0.1)

    def test_val_loss_goes_down(self, shards: tuple[str, str], tmp_path: Path) -> None:
        total = 60
        cfg = config(
            shards,
            tmp_path,
            schedule={"total_steps": total, "warmup_steps": 5, "decay_steps": 10},
            run={"log_every": 10, "eval_every": total, "checkpoint_every": total},
        )
        train(dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, batch_size=8)))
        initial, final = (r["val_loss"] for r in read_log(tmp_path) if "val_loss" in r)
        assert final < initial - 0.5  # nats; 60 steps easily clear this on rewrite chains


class TestResume:
    def test_resumed_run_matches_an_uninterrupted_one(
        self, shards: tuple[str, str], tmp_path: Path
    ) -> None:
        full_dir, resumed_dir = tmp_path / "full", tmp_path / "resumed"
        cfg = config(shards, full_dir)
        total, interrupted_at = cfg.schedule.total_steps, cfg.run.checkpoint_every
        train(cfg)

        resumed_dir.mkdir()
        shutil.copy(
            checkpoint_path(full_dir, interrupted_at), checkpoint_path(resumed_dir, interrupted_at)
        )
        train(config(shards, resumed_dir))

        full = load_checkpoint(checkpoint_path(full_dir, total))["model"]
        resumed = load_checkpoint(checkpoint_path(resumed_dir, total))["model"]
        assert full.keys() == resumed.keys()
        assert all(torch.equal(full[k], resumed[k]) for k in full)
        resumed_log = read_log(resumed_dir)
        assert steps_with(resumed_log, "loss") == every(
            cfg.run.log_every, total, start=interrupted_at
        )

    def test_may_resume_with_different_run_settings(
        self, shards: tuple[str, str], tmp_path: Path
    ) -> None:
        cfg = config(shards, tmp_path)
        total = cfg.schedule.total_steps
        train(cfg)
        checkpoint_path(tmp_path, total).unlink()

        train(config(shards, tmp_path, run={"log_every": 2, "eval_every": total}))
        assert checkpoint_path(tmp_path, total).exists()

    def test_refuses_to_resume_with_a_different_config(
        self, shards: tuple[str, str], tmp_path: Path
    ) -> None:
        cfg = config(shards, tmp_path)
        train(cfg)
        longer = {"total_steps": 2 * cfg.schedule.total_steps, "warmup_steps": 2, "decay_steps": 2}
        with pytest.raises(ResumeMismatchError, match=r"schedule\.total_steps"):
            train(config(shards, tmp_path, schedule=longer))
