"""Configuration dataclasses for RL post-training (GRPO / DAPO / Dr. GRPO / CISPO)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

from ..training.config import OptimConfig, Precision
from .grpo import LossType


@dataclass
class RolloutConfig:
    """How rollouts are sampled and filtered each RL iteration."""

    prompts_per_step: int = 16
    group_size: int = 8
    max_new_tokens: int = 256
    temperature: float = 0.8
    top_k: int | None = None
    top_p: float | None = None
    gen_batch_size: int = 64
    dynamic_sampling: bool = False
    max_oversample_rounds: int = 4

    def __post_init__(self) -> None:
        if self.prompts_per_step < 1:
            raise ValueError(f"prompts_per_step must be >= 1, got {self.prompts_per_step}")
        if self.group_size < 2:  # noqa: PLR2004
            raise ValueError(f"group_size must be >= 2 for group advantages, got {self.group_size}")
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if self.temperature <= 0:
            raise ValueError(
                f"temperature must be positive for RL sampling, got {self.temperature}"
            )
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if self.top_p is not None and not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.gen_batch_size < 1:
            raise ValueError(f"gen_batch_size must be >= 1, got {self.gen_batch_size}")
        if self.max_oversample_rounds < 1:
            raise ValueError(
                f"max_oversample_rounds must be >= 1, got {self.max_oversample_rounds}"
            )


@dataclass
class GRPOAlgoConfig:
    """Algorithmic knobs selecting vanilla GRPO, Dr. GRPO, DAPO, or CISPO."""

    normalize_std: bool = True
    clip_low: float = 0.2
    clip_high: float = 0.2
    loss_type: LossType = "token"
    kl_coef: float = 0.0
    use_cispo: bool = False
    ppo_epochs: int = 2
    mini_batch_size: int = 32
    advantage_eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.clip_low < 0 or self.clip_low > 1 or self.clip_high < 0:
            raise ValueError(
                f"expected 0 <= clip_low <= 1 and clip_high >= 0, got ({self.clip_low}, {self.clip_high})"
            )
        if self.loss_type not in ("token", "sequence"):
            raise ValueError(f"loss_type must be 'token' or 'sequence', got {self.loss_type!r}")
        if self.kl_coef < 0:
            raise ValueError(f"kl_coef must be non-negative, got {self.kl_coef}")
        if self.ppo_epochs < 1:
            raise ValueError(f"ppo_epochs must be >= 1, got {self.ppo_epochs}")
        if self.mini_batch_size < 1:
            raise ValueError(f"mini_batch_size must be >= 1, got {self.mini_batch_size}")
        if self.advantage_eps <= 0:
            raise ValueError(f"advantage_eps must be positive, got {self.advantage_eps}")


@dataclass
class RLEvalConfig:
    """Periodic test-split pass@k evaluation during RL training."""

    every: int = 15
    n_problems: int = 40
    n_samples: int = 8
    temperature: float = 0.8
    max_new_tokens: int = 256
    batch_size: int = 64
    problem_seed: int = 0
    sample_seed: int = 0

    def __post_init__(self) -> None:
        if self.every < 0:
            raise ValueError(f"eval.every must be >= 0 (0 disables), got {self.every}")
        if self.n_problems < 1:
            raise ValueError(f"eval.n_problems must be >= 1, got {self.n_problems}")
        if self.n_samples < 1:
            raise ValueError(f"eval.n_samples must be >= 1, got {self.n_samples}")
        if self.temperature < 0:
            raise ValueError(f"eval.temperature must be >= 0, got {self.temperature}")
        if self.max_new_tokens < 1:
            raise ValueError(f"eval.max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if self.batch_size < 1:
            raise ValueError(f"eval.batch_size must be >= 1, got {self.batch_size}")


@dataclass
class RLRunConfig:
    """Output directory, logging, checkpointing, and device."""

    out_dir: str = "runs/rl_v1"
    log_every: int = 1
    checkpoint_every: int = 20
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.log_every < 1:
            raise ValueError(f"log_every must be >= 1, got {self.log_every}")
        if self.checkpoint_every < 1:
            raise ValueError(f"checkpoint_every must be >= 1, got {self.checkpoint_every}")


@dataclass
class RLConfig:
    """Complete specification of one RL post-training run."""

    init_from: str = "runs/sft_v1/ckpt_000300.pt"
    task_max_steps: int = 6
    total_steps: int = 60
    lr: float = 5e-5
    min_lr: float = 5e-6
    warmup_steps: int = 5
    precision: Precision = "bfloat16"
    seed: int = 0
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    algo: GRPOAlgoConfig = field(default_factory=GRPOAlgoConfig)
    optim: OptimConfig = field(
        default_factory=lambda: OptimConfig(weight_decay=0.0, beta2=0.99, grad_clip=1.0)
    )
    eval: RLEvalConfig = field(default_factory=RLEvalConfig)
    run: RLRunConfig = field(default_factory=RLRunConfig)

    def __post_init__(self) -> None:
        if self.task_max_steps < 1:
            raise ValueError(f"task_max_steps must be >= 1, got {self.task_max_steps}")
        if self.total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {self.total_steps}")
        if self.lr <= 0 or self.min_lr < 0 or self.min_lr > self.lr:
            raise ValueError(
                f"expected 0 <= min_lr <= lr and lr > 0, got ({self.min_lr}, {self.lr})"
            )
        if self.warmup_steps < 0 or self.warmup_steps > self.total_steps:
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) must be in [0, total_steps={self.total_steps}]"
            )

    def current_lr(self, step: int) -> float:
        """Linear warmup for `warmup_steps`, then linear decay from `lr` down to `min_lr`."""
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return self.lr * (step + 1) / self.warmup_steps
        decay_steps = max(self.total_steps - self.warmup_steps, 1)
        progress = min((step - self.warmup_steps) / decay_steps, 1.0)
        return self.lr + progress * (self.min_lr - self.lr)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)
