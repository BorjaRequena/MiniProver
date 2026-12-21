"""Reinforcement learning post-training primitives (GRPO, Dr. GRPO, DAPO, CISPO)."""

from .config import GRPOAlgoConfig, RLConfig, RLEvalConfig, RLRunConfig, RolloutConfig
from .grpo import GRPOLossStats, LossType, group_advantages, grpo_loss
from .logprobs import completion_mask, sequence_logprobs_and_entropy
from .rollout import RolloutBatch, collect_rollouts
from .trainer import train_rl

__all__ = [
    "GRPOAlgoConfig",
    "GRPOLossStats",
    "LossType",
    "RLConfig",
    "RLEvalConfig",
    "RLRunConfig",
    "RolloutBatch",
    "RolloutConfig",
    "collect_rollouts",
    "completion_mask",
    "group_advantages",
    "grpo_loss",
    "sequence_logprobs_and_entropy",
    "train_rl",
]
