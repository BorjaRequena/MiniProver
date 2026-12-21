"""Batched rollout collection, exact verification, and DAPO dynamic sampling."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch import Tensor

from ..data.chat import extract_completion, render_prompt
from ..generation import generate, left_pad
from ..model import Transformer
from ..tasks import Split, Task
from ..tokenizer import CharTokenizer
from .logprobs import completion_mask


@dataclass(frozen=True)
class _PromptGroup:
    """One prompt's token ids together with its G trimmed completions and rewards."""

    prompt_ids: list[int]
    completions: list[list[int]]
    rewards: list[float]

    @property
    def has_variance(self) -> bool:
        return min(self.rewards) < max(self.rewards)

    @property
    def all_pass(self) -> bool:
        return min(self.rewards) >= 1.0

    @property
    def all_fail(self) -> bool:
        return max(self.rewards) <= 0.0


@dataclass(frozen=True)
class RolloutBatch:
    """One RL iteration's collected trajectories, masks, rewards, and group diagnostics."""

    tokens: Tensor  # (P * G, L) CPU int64: left-padded prompts + right-padded completions
    pad_lengths: Tensor  # (P * G,) CPU int64: left padding per row
    mask: Tensor  # (P * G, L - 1) CPU bool: active completion tokens (aligned with tokens[:, 1:])
    rewards: Tensor  # (P, G) CPU float32
    prompt_len: int
    prompts_tried: int
    groups_all_pass: int
    groups_all_fail: int
    mean_completion_len: float
    mean_pass_len: float | None
    mean_fail_len: float | None

    @property
    def n_prompts(self) -> int:
        return int(self.rewards.shape[0])

    @property
    def group_size(self) -> int:
        return int(self.rewards.shape[1])


def _trim_after_first_eos(seq: list[int], eos_id: int) -> list[int]:
    """Keep generated tokens up to and including the first `eos_id`."""
    try:
        idx = seq.index(eos_id)
        return seq[: idx + 1]
    except ValueError:
        return seq


def _sample_and_score_round[P](
    model: Transformer,
    tokenizer: CharTokenizer,
    task: Task[P],
    *,
    n_prompts: int,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    gen_batch_size: int,
    problem_rng: random.Random,
    sample_generator: torch.Generator,
    split: Split,
) -> list[_PromptGroup]:
    """Generate `group_size` completions for `n_prompts` fresh problems and score each."""
    device = next(model.parameters()).device
    problems = [task.sample_problem(problem_rng, split) for _ in range(n_prompts)]
    encoded_prompts = [tokenizer.encode(render_prompt(task.prompt(p))) for p in problems]
    flat_prompts = [ids for ids in encoded_prompts for _ in range(group_size)]

    flat_comp_ids: list[list[int]] = []
    flat_comp_text: list[str] = []
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(flat_prompts), gen_batch_size):
            chunk = flat_prompts[start : start + gen_batch_size]
            padded, pad_lengths = left_pad(chunk, tokenizer.pad_id)
            chunk_prompt_len = padded.shape[1]
            budget = min(max_new_tokens, model.config.max_seq_len - chunk_prompt_len)
            if budget < 1:
                raise ValueError(
                    f"prompt length {chunk_prompt_len} leaves no room in max_seq_len={model.config.max_seq_len}"
                )
            generated = generate(
                model,
                padded.to(device),
                budget,
                pad_lengths=pad_lengths.to(device),
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_id=tokenizer.eos_id,
                generator=sample_generator,
            )
            gen_only = generated[:, chunk_prompt_len:].cpu().tolist()
            for row in gen_only:
                trimmed = _trim_after_first_eos(row, tokenizer.eos_id)
                flat_comp_ids.append(trimmed)
                flat_comp_text.append(extract_completion(tokenizer.decode(trimmed)))
    finally:
        model.train(was_training)

    groups: list[_PromptGroup] = []
    for i, (problem, prompt_ids) in enumerate(zip(problems, encoded_prompts, strict=True)):
        lo, hi = i * group_size, (i + 1) * group_size
        rewards = [float(task.reward(problem, text)) for text in flat_comp_text[lo:hi]]
        groups.append(_PromptGroup(prompt_ids, flat_comp_ids[lo:hi], rewards))
    return groups


def _assemble_batch(
    groups: list[_PromptGroup],
    *,
    pad_id: int,
    eos_id: int,
    max_seq_len: int,
    prompts_tried: int,
    groups_all_pass: int,
    groups_all_fail: int,
) -> RolloutBatch:
    """Pack `_PromptGroup` instances into one rectangular, context-safe `RolloutBatch`."""
    flat_prompts: list[list[int]] = []
    flat_comps: list[list[int]] = []
    reward_rows: list[list[float]] = []

    for group in groups:
        for comp_ids in group.completions:
            flat_prompts.append(group.prompt_ids)
            flat_comps.append(comp_ids)
        reward_rows.append(group.rewards)

    padded_prompts, pad_lengths = left_pad(flat_prompts, pad_id)
    prompt_len = int(padded_prompts.shape[1])
    max_allowed_comp = max_seq_len - prompt_len
    if max_allowed_comp < 1:
        raise ValueError(f"prompt_len ({prompt_len}) >= max_seq_len ({max_seq_len})")

    max_comp_len = min(max((len(c) for c in flat_comps), default=1), max_allowed_comp)
    padded_comps = torch.tensor(
        [c[:max_comp_len] + [eos_id] * max(max_comp_len - len(c), 0) for c in flat_comps],
        dtype=torch.long,
    )
    tokens = torch.cat([padded_prompts, padded_comps], dim=1)
    mask = completion_mask(tokens, prompt_len=prompt_len, eos_id=eos_id)
    rewards_tensor = torch.tensor(reward_rows, dtype=torch.float32)

    lengths = mask.sum(dim=-1).float()
    flat_rewards = rewards_tensor.reshape(-1)
    passed = flat_rewards >= 1.0
    failed = ~passed
    mean_pass_len = lengths[passed].mean().item() if passed.any() else None
    mean_fail_len = lengths[failed].mean().item() if failed.any() else None

    return RolloutBatch(
        tokens=tokens,
        pad_lengths=pad_lengths,
        mask=mask,
        rewards=rewards_tensor,
        prompt_len=prompt_len,
        prompts_tried=prompts_tried,
        groups_all_pass=groups_all_pass,
        groups_all_fail=groups_all_fail,
        mean_completion_len=lengths.mean().item(),
        mean_pass_len=mean_pass_len,
        mean_fail_len=mean_fail_len,
    )


def collect_rollouts[P](
    model: Transformer,
    tokenizer: CharTokenizer,
    task: Task[P],
    *,
    n_prompts: int,
    group_size: int,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_k: int | None = None,
    top_p: float | None = None,
    gen_batch_size: int = 64,
    dynamic_sampling: bool = False,
    max_oversample_rounds: int = 4,
    problem_rng: random.Random,
    sample_generator: torch.Generator,
    split: Split = "train",
) -> RolloutBatch:
    """Collect a batch of `(prompt, group_size completions, rewards)` for one RL step.

    When `dynamic_sampling` is True (DAPO), groups whose rewards have zero variance
    (which yield zero GRPO advantage) are discarded and replaced by oversampling up to
    `max_oversample_rounds` rounds. `prompts_tried` counts every prompt actually
    generated across rounds so rollout-budget comparisons stay exact.
    """
    prompts_tried = 0
    all_pass = 0
    all_fail = 0
    kept: list[_PromptGroup] = []
    fallback: list[_PromptGroup] = []

    max_rounds = max_oversample_rounds if dynamic_sampling else 1
    for _ in range(max_rounds):
        needed = n_prompts - len(kept)
        if needed <= 0:
            break
        batch_prompts = n_prompts if dynamic_sampling else needed
        groups = _sample_and_score_round(
            model,
            tokenizer,
            task,
            n_prompts=batch_prompts,
            group_size=group_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            gen_batch_size=gen_batch_size,
            problem_rng=problem_rng,
            sample_generator=sample_generator,
            split=split,
        )
        fallback = groups
        prompts_tried += len(groups)
        for group in groups:
            all_pass += int(group.all_pass)
            all_fail += int(group.all_fail)
            if len(kept) < n_prompts and (not dynamic_sampling or group.has_variance):
                kept.append(group)

    chosen = kept if kept else fallback[:n_prompts]
    return _assemble_batch(
        chosen,
        pad_id=tokenizer.pad_id,
        eos_id=tokenizer.eos_id,
        max_seq_len=model.config.max_seq_len,
        prompts_tried=prompts_tried,
        groups_all_pass=all_pass,
        groups_all_fail=all_fail,
    )
