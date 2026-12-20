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
class MixShard:
    """One source in a training mixture. Weights are relative; they need not sum to 1."""

    shard: str  # a .npy shard written by data.build
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.shard:
            raise ValueError("shard must be a non-empty path")
        if self.weight <= 0:
            raise ValueError(f"weight must be positive, got {self.weight}")


@dataclass(frozen=True)
class ValShard:
    """A named validation shard. The name `val` is logged as `val_loss`."""

    name: str
    shard: str

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must be a non-empty string")
        if not self.shard:
            raise ValueError("shard must be a non-empty path")


@dataclass(frozen=True)
class DataConfig:
    mixture: list[MixShard]
    val_shards: list[ValShard] = field(default_factory=list)
    batch_size: int = 64
    seq_len: int = 256

    def __post_init__(self) -> None:
        _require_positive(self, "batch_size", "seq_len")
        if not self.mixture:
            raise ValueError("mixture must contain at least one shard")
        names = [entry.name for entry in self.val_shards]
        if len(names) != len(set(names)):
            raise ValueError(f"val shard names must be unique, got {names}")


def val_loss_key(name: str) -> str:
    """Metric name for a validation shard. `val` stays `val_loss` for older runs."""
    return "val_loss" if name == "val" else f"{name}_val_loss"


def normalize_config_dict(config: dict[str, Any]) -> dict[str, Any]:
    """Rewrite legacy `data.train_shard` / `data.val_shard` into mixture / val_shards.

    Saved configs and YAML from before the mixture schema still load, and a
    resume comparison sees the same keys on both sides.
    """
    normalized = dataclasses.asdict(config) if dataclasses.is_dataclass(config) else dict(config)
    data = normalized.get("data")
    if not isinstance(data, dict):
        return normalized
    data = dict(data)
    if "train_shard" in data:
        if "mixture" in data:
            raise ValueError("data cannot set both train_shard and mixture")
        data["mixture"] = [{"shard": data.pop("train_shard"), "weight": 1.0}]
    if "val_shard" in data:
        if "val_shards" in data:
            raise ValueError("data cannot set both val_shard and val_shards")
        shard = data.pop("val_shard")
        data["val_shards"] = [] if shard is None else [{"name": "val", "shard": shard}]
    normalized["data"] = data
    return normalized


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
    init_from: str | None = None  # another run's checkpoint; loads weights, optionally optimizer
    load_optimizer: bool = True  # False for SFT: weights-only init with a fresh optimizer + warmup

    def __post_init__(self) -> None:
        if self.data.seq_len > self.model.max_seq_len:
            raise ValueError(
                f"data.seq_len={self.data.seq_len} exceeds model.max_seq_len={self.model.max_seq_len}"
            )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TrainConfig:
        """Rebuild from a serialized dict (e.g. a checkpoint or config.json).

        Rewrites legacy `data.train_shard` / `val_shard` keys and lets each
        dataclass supply its own defaults for fields added since it was saved.
        """
        normalized = normalize_config_dict(raw)
        data_section = dict(normalized["data"])
        data_section["mixture"] = [MixShard(**entry) for entry in data_section["mixture"]]
        if "val_shards" in data_section:
            data_section["val_shards"] = [ValShard(**entry) for entry in data_section["val_shards"]]
        sections = {"model", "data", "run", "optim", "schedule"}
        rest = {k: v for k, v in normalized.items() if k not in sections}
        return cls(
            model=ModelConfig(**normalized["model"]),
            data=DataConfig(**data_section),
            run=RunConfig(**normalized["run"]),
            optim=OptimConfig(**normalized["optim"]) if "optim" in normalized else OptimConfig(),
            schedule=(
                ScheduleConfig(**normalized["schedule"])
                if "schedule" in normalized
                else ScheduleConfig()
            ),
            **rest,
        )
