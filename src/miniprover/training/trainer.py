"""The trainer shared by pre-training, mid-training and SFT.

    state = init_state(config)                 seeded model, optimizer, batch generator
    resume(state, latest checkpoint)           if the run directory has one
    initialize_from(state, config.init_from)   else, if branching from another run
    while state.step < total_steps:
        stats = train_step(model, opt, batch)  forward, loss, backward, clip, update
        log / evaluate / checkpoint when due

Everything random is seeded from `TrainConfig.seed` and every random state is
checkpointed, so a resumed run matches an uninterrupted one bit for bit (on CPU).
"""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from ..data.build import load_mask, load_shard
from ..model import Transformer
from .batch import Batch, sample_batch, sample_mixture
from .checkpoint import checkpoint_path, latest_checkpoint, load_checkpoint, save_checkpoint
from .config import Precision, TrainConfig, val_loss_key
from .loss import cross_entropy_loss
from .metrics import MetricsLog, Throughput
from .optim import build_optimizer
from .state import TrainState

logger = logging.getLogger(__name__)

AMP_DTYPES: dict[Precision, torch.dtype | None] = {"bfloat16": torch.bfloat16, "float32": None}


class ResumeMismatchError(ValueError):
    """The run directory holds a checkpoint written by a different config."""


class InitFromError(ValueError):
    """`init_from` does not name a checkpoint this run can start from."""


@dataclass(frozen=True)
class StepStats:
    """Detached 0-dim tensors on the model's device. Reading one with .item()
    waits for the device to finish, so the loop reads them only when it logs."""

    loss: Tensor
    grad_norm: Tensor  # total gradient norm before clipping


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(
    device: torch.device, dtype: torch.dtype | None
) -> contextlib.AbstractContextManager[Any]:
    """Autocast to `dtype` on `device`, or a no-op when dtype is None (full fp32)."""
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def train_step(
    model: Transformer,
    optimizer: torch.optim.Optimizer,
    batch: Batch,
    *,
    lr: float,
    grad_clip: float,
    amp_dtype: torch.dtype | None,
) -> StepStats:
    """One optimizer step on one batch.

    Sets `lr` on every parameter group, moves the batch to the model's device,
    runs the forward pass and the loss under `autocast(device, amp_dtype)`,
    backpropagates, clips the total gradient norm to `grad_clip`, steps the
    optimizer, and frees the gradients (set to None, not zeroed).

    Args:
        model (Transformer): The model, already on its device
        optimizer (torch.optim.Optimizer): The optimizer over the model's parameters
        batch (Batch): The CPU batch to train on
        lr (float): The learning rate for this step
        grad_clip (float): The maximum total gradient norm
        amp_dtype (torch.dtype, optional): The autocast dtype; None runs in fp32
    Returns:
        StepStats: The loss before the update and the gradient norm before clipping
    """
    device = next(model.parameters()).device
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    loss_mask = None if batch.loss_mask is None else batch.loss_mask.to(device)
    with autocast(device, amp_dtype):
        logits = model(batch.inputs.to(device))
        loss = cross_entropy_loss(logits, batch.targets.to(device), loss_mask)
    loss.backward()
    preclip_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return StepStats(loss=loss.detach(), grad_norm=preclip_norm.detach())


@torch.no_grad()
def evaluate(
    model: Transformer,
    tokens: npt.NDArray[np.uint8],
    *,
    batch_size: int,
    seq_len: int,
    n_batches: int,
    seed: int,
    amp_dtype: torch.dtype | None,
    mask: npt.NDArray[np.uint8] | None = None,
) -> float:
    """Token-level mean loss over `n_batches` windows drawn with a fixed seed, so
    every call sees the same windows and values are comparable across the run."""
    device = next(model.parameters()).device
    rng = np.random.default_rng(seed)
    was_training = model.training
    model.eval()
    total_loss = torch.zeros((), device=device)
    total_tokens = torch.zeros((), device=device)
    for _ in range(n_batches):
        batch = sample_batch(tokens, batch_size=batch_size, seq_len=seq_len, rng=rng, mask=mask)
        targets = batch.targets.to(device)
        loss_mask = None if batch.loss_mask is None else batch.loss_mask.to(device)
        with autocast(device, amp_dtype):
            logits = model(batch.inputs.to(device))
        n_tokens = targets.numel() if loss_mask is None else loss_mask.sum()
        total_loss += cross_entropy_loss(logits, targets, loss_mask) * n_tokens
        total_tokens += n_tokens
    model.train(was_training)
    return (total_loss / total_tokens.clamp(min=1)).item()


def init_state(config: TrainConfig, device: torch.device) -> TrainState:
    """A fresh state. The same seed gives the same initial weights and the same batches."""
    torch.manual_seed(config.seed)
    model = Transformer(config.model).to(device)
    return TrainState(
        model=model,
        optimizer=build_optimizer(model, config.optim),
        rng=np.random.default_rng(config.seed),
    )


def resume(state: TrainState, path: Path, config: TrainConfig) -> None:
    """Restore `state` from a checkpoint written by the same config, up to `config.run`."""
    payload = load_checkpoint(path)
    saved = TrainConfig.from_dict(payload["train_config"])
    changed = _changed_fields(saved.to_dict(), config.to_dict(), ignore={"run"})
    if changed:
        raise ResumeMismatchError(
            f"{path} was written by a different config; changed fields: {changed}"
        )
    state.load_state_dict(payload)
    logger.info("resumed from %s at step %d", path, state.step)


def initialize_from(state: TrainState, path: Path, config: TrainConfig) -> None:
    """Start a new run from another run's checkpoint.

    Loads weights and, when `config.load_optimizer` is True, optimizer state.
    Step stays 0 and the data RNG stays the one `init_state` seeded: the
    schedule, the data and the run directory are new, so this is a branch, not
    a continuation.
    """
    if not path.is_file():
        raise InitFromError(f"{path} not found")
    payload = load_checkpoint(path)
    try:
        parent_step = state.load_weights(payload, load_optimizer=config.load_optimizer)
    except (KeyError, TypeError, ValueError) as err:
        raise InitFromError(f"{path}: {err}") from err
    logger.info(
        "initialized from %s (parent step %s, optimizer=%s)",
        path,
        parent_step,
        "loaded" if config.load_optimizer else "fresh",
    )


def train(config: TrainConfig) -> Path:
    """Run, or resume, training. Returns the path of the final checkpoint."""
    out_dir = Path(config.run.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(config.to_dict(), indent=2))
    metrics = MetricsLog(out_dir / "log.jsonl")

    amp_dtype = AMP_DTYPES[config.precision]
    state = init_state(config, resolve_device(config.run.device))
    if (path := latest_checkpoint(out_dir)) is not None:
        resume(state, path, config)
    elif config.init_from is not None:
        initialize_from(state, Path(config.init_from), config)
    next_batch = partial(
        sample_mixture,
        [load_shard(entry.shard) for entry in config.data.mixture],
        [entry.weight for entry in config.data.mixture],
        batch_size=config.data.batch_size,
        seq_len=config.data.seq_len,
        rng=state.rng,
        masks=[load_mask(entry.shard) for entry in config.data.mixture],
    )
    validators = _validators(config, state.model, amp_dtype)

    if validators and state.step == 0:
        metrics.log(0, **{name: evaluate_val() for name, evaluate_val in validators})
    throughput = Throughput()
    total = config.schedule.total_steps
    while state.step < total:
        lr = config.schedule.lr(state.step)
        batch = next_batch()
        stats = train_step(
            state.model,
            state.optimizer,
            batch,
            lr=lr,
            grad_clip=config.optim.grad_clip,
            amp_dtype=amp_dtype,
        )
        state.step += 1
        throughput.add(batch.inputs.numel())

        if _due(state.step, config.run.log_every, total):
            metrics.log(
                state.step,
                loss=stats.loss.item(),  # waits for the device, so the rate below is real
                grad_norm=stats.grad_norm.item(),
                lr=lr,
                tok_per_s=throughput.rate(),
            )
        if validators and _due(state.step, config.run.eval_every, total):
            metrics.log(state.step, **{name: evaluate_val() for name, evaluate_val in validators})
            throughput.reset()
        if _due(state.step, config.run.checkpoint_every, total):
            _save(state, config, out_dir)
            throughput.reset()
    return checkpoint_path(out_dir, state.step)


def _due(step: int, every: int, total: int) -> bool:
    """Periodic actions run every `every` steps, and always after the last one."""
    return step % every == 0 or step == total


def _validators(
    config: TrainConfig, model: Transformer, amp_dtype: torch.dtype | None
) -> list[tuple[str, Callable[[], float]]]:
    """One named validation loss per val shard. Empty when the run has none."""
    return [
        (
            val_loss_key(spec.name),
            partial(
                evaluate,
                model,
                load_shard(spec.shard),
                batch_size=config.data.batch_size,
                seq_len=config.data.seq_len,
                n_batches=config.run.eval_batches,
                seed=config.seed + 1 + i,
                amp_dtype=amp_dtype,
                mask=load_mask(spec.shard),
            ),
        )
        for i, spec in enumerate(config.data.val_shards)
    ]


def _save(state: TrainState, config: TrainConfig, out_dir: Path) -> Path:
    payload = state.state_dict() | {"train_config": config.to_dict()}
    return save_checkpoint(checkpoint_path(out_dir, state.step), payload)


def _changed_fields(
    saved: dict[str, Any], current: dict[str, Any], *, ignore: set[str], prefix: str = ""
) -> list[str]:
    """Dotted names of the fields whose values differ, e.g. ['schedule.max_lr']."""
    changed = []
    for key in sorted(saved.keys() | current.keys()):
        if key in ignore:
            continue
        old, new = saved.get(key), current.get(key)
        if isinstance(old, dict) and isinstance(new, dict):
            changed += _changed_fields(old, new, ignore=set(), prefix=f"{prefix}{key}.")
        elif old != new:
            changed.append(f"{prefix}{key}")
    return changed
