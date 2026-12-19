"""Training configuration: one typed schema, grouped by what each part controls.

`TrainConfig` is the single source of truth for a run. YAML files and command
line overrides only fill it in (see `miniprover.cli.config`). The trainer receives a
validated `TrainConfig` and nothing else.

Every field outside `run` determines the trained weights. Fields in `run` only
decide where the run lives and how often it reports, so a run may be resumed
with different values for them.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Literal

from ..model import ModelConfig
from .schedule import wsd_lr

Precision = Literal["bfloat16", "float32"]


def _require_positive(config: object, *names: str) -> None:
    for name in names:
        if getattr(config, name) < 1:
            raise ValueError(f"{name} must be at least 1, got {getattr(config, name)}")


@dataclass(frozen=True)
class DataConfig:
    train_shard: str  # a .npy shard written by data.build
    val_shard: str | None = None
    batch_size: int = 64
    seq_len: int = 256

    def __post_init__(self) -> None:
        _require_positive(self, "batch_size", "seq_len")


@dataclass(frozen=True)
class OptimConfig:
    """AdamW. The learning rate is not here: the schedule sets it every step."""

    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0


@dataclass(frozen=True)
class ScheduleConfig:
    """Warmup-stable-decay; see `schedule.wsd_lr`."""

    total_steps: int = 1500
    warmup_steps: int = 50
    decay_steps: int = 300
    max_lr: float = 3e-3
    min_lr: float = 3e-4

    def __post_init__(self) -> None:
        _require_positive(self, "total_steps")
        self.lr(0)  # wsd_lr rejects impossible lengths

    def lr(self, step: int) -> float:
        return wsd_lr(
            step,
            max_lr=self.max_lr,
            min_lr=self.min_lr,
            total_steps=self.total_steps,
            warmup_steps=self.warmup_steps,
            decay_steps=self.decay_steps,
        )


@dataclass(frozen=True)
class RunConfig:
    """Where the run lives and how often it reports. None of it changes the weights."""

    out_dir: str
    device: str = "auto"  # auto picks cuda, then mps, then cpu
    log_every: int = 10
    eval_every: int = 100
    eval_batches: int = 20
    checkpoint_every: int = 200

    def __post_init__(self) -> None:
        _require_positive(self, "log_every", "eval_every", "eval_batches", "checkpoint_every")


@dataclass(frozen=True)
class TrainConfig:
    model: ModelConfig
    data: DataConfig
    run: RunConfig
    optim: OptimConfig = field(default_factory=OptimConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    precision: Precision = "bfloat16"  # autocast dtype; weights and optimizer state stay fp32
    seed: int = 0
    init_from: str | None = None  # another run's checkpoint; loads weights and optimizer, not step

    def __post_init__(self) -> None:
        if self.data.seq_len > self.model.max_seq_len:
            raise ValueError(
                f"data.seq_len={self.data.seq_len} exceeds model.max_seq_len={self.model.max_seq_len}"
            )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)
