"""Warmup-stable-decay (WSD) learning-rate schedule.

    lr
    max_lr |      _______________________
           |     /                       \\
           |    /                         \\
    min_lr |   /                           \\___
           +---------------------------------------- step
           0  warmup                 decay_start  total_steps
"""

from __future__ import annotations


def wsd_lr(
    step: int,
    *,
    max_lr: float,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    min_lr: float = 0.0,
) -> float:
    """The learning rate at optimizer step `step` (0-indexed).

    warmup  step < warmup_steps:      linear, max_lr * (step + 1) / warmup_steps,
                                      so step 0 already moves and the last warmup
                                      step reaches max_lr
    stable  up to decay_start:        max_lr, where decay_start = total_steps - decay_steps
    decay   decay_start <= step:      linear from max_lr to min_lr, reached exactly at
                                      the last step, total_steps - 1
    after   step >= total_steps:      min_lr

    Args:
        step (int): The optimizer step, 0-indexed
        max_lr (float): The peak learning rate, held through the stable phase
        total_steps (int): The number of optimizer steps in the run
        warmup_steps (int): The length of the warmup; 0 starts at max_lr
        decay_steps (int): The length of the decay; 0 never decays
        min_lr (float): The learning rate at the end of the decay
    Returns:
        float: The learning rate
    Raises:
        ValueError: If step or a length is negative, or warmup_steps + decay_steps
            exceeds total_steps. The message names the offending argument
    """
    if step < 0:
        raise ValueError(f"step must be non-negative, got {step}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
    if decay_steps < 0:
        raise ValueError(f"decay_steps must be non-negative, got {decay_steps}")
    if warmup_steps + decay_steps > total_steps:
        raise ValueError(
            f"warmup_steps + decay_steps = {warmup_steps + decay_steps} must be at most "
            f"total_steps = {total_steps}"
        )

    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step < total_steps - decay_steps:
        return max_lr
    if step >= total_steps:
        return min_lr

    return (max_lr - min_lr) * (total_steps - step - 1) / decay_steps + min_lr
