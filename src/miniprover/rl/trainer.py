"""RL post-training loop for GRPO, Dr. GRPO, DAPO, and CISPO.

Each outer step:
  1. Roll out G completions per prompt under the current policy pi_old and verify them.
  2. Cache pi_old (and frozen SFT pi_ref when kl_coef > 0) token log-probs.
  3. Compute group-relative advantages (with or without std normalization).
  4. Run `ppo_epochs` epochs of mini-batch gradient updates with clipped surrogate + k3 KL.
  5. Log rich training & length/entropy/clip diagnostics, run periodic test pass@k eval,
     and save checkpoints compatible with `miniprover eval`.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import random
import time
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

from ..eval import (
    ModelCompleter,
    SamplingConfig,
    evaluate_problems,
    make_scorer,
    sample_eval_problems,
)
from ..model import Transformer
from ..tasks.rewrite import RewriteTask, Theorem
from ..tokenizer import CharTokenizer
from ..training.checkpoint import checkpoint_path, load_model, save_checkpoint
from ..training.metrics import MetricsLog
from ..training.optim import build_optimizer
from ..training.trainer import AMP_DTYPES, autocast, resolve_device
from .config import RLConfig
from .grpo import group_advantages, grpo_loss
from .logprobs import sequence_logprobs_and_entropy
from .rollout import RolloutBatch, collect_rollouts


@torch.no_grad()
def _score_rollouts(
    model: Transformer,
    tokens: Tensor,
    pad_lengths: Tensor,
    *,
    temperature: float,
    batch_size: int,
    amp_dtype: torch.dtype | None,
) -> tuple[Tensor, Tensor]:
    """Compute `(logprobs, entropy)` for a rollout batch in chunks (no grad)."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    lp_chunks: list[Tensor] = []
    ent_chunks: list[Tensor] = []
    try:
        for start in range(0, tokens.shape[0], batch_size):
            tok_chunk = tokens[start : start + batch_size].to(device)
            pad_chunk = pad_lengths[start : start + batch_size].to(device)
            with autocast(device, amp_dtype):
                logits = model(tok_chunk, pad_lengths=pad_chunk)
            lp, ent = sequence_logprobs_and_entropy(logits, tok_chunk, temperature=temperature)
            lp_chunks.append(lp.cpu())
            ent_chunks.append(ent.cpu())
    finally:
        model.train(was_training)
    return torch.cat(lp_chunks, dim=0), torch.cat(ent_chunks, dim=0)


def _update_step(
    model: Transformer,
    optimizer: torch.optim.Optimizer,
    rollouts: RolloutBatch,
    *,
    old_logprobs: Tensor,
    ref_logprobs: Tensor | None,
    advantages: Tensor,
    config: RLConfig,
    lr: float,
    amp_dtype: torch.dtype | None,
    perm_generator: torch.Generator,
) -> dict[str, float]:
    """Run `ppo_epochs` mini-batch updates over `rollouts`, returning averaged diagnostics."""
    device = next(model.parameters()).device
    for group in optimizer.param_groups:
        group["lr"] = lr

    flat_adv = advantages.reshape(-1)
    n_seqs = rollouts.tokens.shape[0]
    mb_size = min(config.algo.mini_batch_size, n_seqs)
    temperature = config.rollout.temperature

    policy_losses: list[float] = []
    kls: list[float] = []
    clip_fracs: list[float] = []
    entropies: list[float] = []
    grad_norms: list[float] = []

    model.train()
    for _ in range(config.algo.ppo_epochs):
        perm = torch.randperm(n_seqs, generator=perm_generator)
        for start in range(0, n_seqs, mb_size):
            idx = perm[start : start + mb_size]
            tok_mb = rollouts.tokens[idx].to(device)
            pad_mb = rollouts.pad_lengths[idx].to(device)
            mask_mb = rollouts.mask[idx].to(device)
            old_mb = old_logprobs[idx].to(device)
            adv_mb = flat_adv[idx].to(device)
            ref_mb = None if ref_logprobs is None else ref_logprobs[idx].to(device)

            with autocast(device, amp_dtype):
                logits = model(tok_mb, pad_lengths=pad_mb)
            curr_lp, ent = sequence_logprobs_and_entropy(logits, tok_mb, temperature=temperature)
            stats = grpo_loss(
                curr_lp,
                old_mb,
                adv_mb,
                mask_mb,
                clip_low=config.algo.clip_low,
                clip_high=config.algo.clip_high,
                loss_type=config.algo.loss_type,
                ref_logprobs=ref_mb,
                kl_coef=config.algo.kl_coef,
                use_cispo=config.algo.use_cispo,
            )
            stats.loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.optim.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            active_f = mask_mb.float()
            mean_ent = (ent.detach() * active_f).sum() / active_f.sum().clamp(min=1.0)

            policy_losses.append(stats.policy_loss.item())
            kls.append(stats.kl.item())
            clip_fracs.append(stats.clip_frac.item())
            entropies.append(mean_ent.item())
            grad_norms.append(grad_norm.item())

    return {
        "policy_loss": sum(policy_losses) / len(policy_losses),
        "kl": sum(kls) / len(kls),
        "clip_frac": sum(clip_fracs) / len(clip_fracs),
        "entropy": sum(entropies) / len(entropies),
        "grad_norm": sum(grad_norms) / len(grad_norms),
    }


def _evaluate_policy(
    model: Transformer,
    tokenizer: CharTokenizer,
    task: RewriteTask,
    eval_problems: Sequence[Theorem],
    config: RLConfig,
) -> dict[str, float]:
    """Evaluate pass@k on a fixed test-split theorem set."""
    cfg = config.eval
    sampling = SamplingConfig(
        temperature=cfg.temperature,
        max_new_tokens=cfg.max_new_tokens,
        batch_size=cfg.batch_size,
        seed=cfg.sample_seed,
        prompt_format="chat",
    )
    completer = ModelCompleter(model, tokenizer, sampling)
    summary = evaluate_problems(
        eval_problems,
        completer=completer,
        prompt_fn=task.prompt,
        score_fn=make_scorer(task),
        n_samples=cfg.n_samples,
    )
    return {f"val_pass_at_{k}": val for k, val in summary.overall.pass_at_k.items()}


def _save_rl_checkpoint(
    model: Transformer,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: RLConfig,
    out_dir: Path,
) -> Path:
    payload = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_config": dataclasses.asdict(model.config),
        "rl_config": config.to_dict(),
    }
    return save_checkpoint(checkpoint_path(out_dir, step), payload)


def train_rl(config: RLConfig) -> Path:
    """Run RL post-training (GRPO / Dr. GRPO / DAPO / CISPO) and return final checkpoint path."""
    out_dir = Path(config.run.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(config.to_dict(), indent=2))
    metrics = MetricsLog(out_dir / "log.jsonl")

    device = resolve_device(config.run.device)
    amp_dtype = AMP_DTYPES[config.precision]
    torch.manual_seed(config.seed)

    model = load_model(config.init_from, device=device)
    model.train()

    ref_model: Transformer | None = None
    if config.algo.kl_coef > 0:
        ref_model = copy.deepcopy(model).eval()
        for param in ref_model.parameters():
            param.requires_grad_(False)

    optimizer = build_optimizer(model, config.optim)
    tokenizer = CharTokenizer()
    task = RewriteTask(max_steps=config.task_max_steps)

    problem_rng = random.Random(config.seed)
    sample_gen = torch.Generator(device=device).manual_seed(config.seed)
    perm_gen = torch.Generator().manual_seed(config.seed + 1)

    eval_problems = (
        sample_eval_problems(task, config.eval.n_problems, seed=config.eval.problem_seed)
        if config.eval.every > 0
        else []
    )
    if eval_problems:
        metrics.log(0, **_evaluate_policy(model, tokenizer, task, eval_problems, config))

    total_rollouts_seen = 0
    total_tokens_seen = 0
    for step in range(1, config.total_steps + 1):
        t0 = time.perf_counter()
        rollouts = collect_rollouts(
            model,
            tokenizer,
            task,
            n_prompts=config.rollout.prompts_per_step,
            group_size=config.rollout.group_size,
            max_new_tokens=config.rollout.max_new_tokens,
            temperature=config.rollout.temperature,
            top_k=config.rollout.top_k,
            top_p=config.rollout.top_p,
            gen_batch_size=config.rollout.gen_batch_size,
            dynamic_sampling=config.rollout.dynamic_sampling,
            max_oversample_rounds=config.rollout.max_oversample_rounds,
            problem_rng=problem_rng,
            sample_generator=sample_gen,
        )
        old_logprobs, _ = _score_rollouts(
            model,
            rollouts.tokens,
            rollouts.pad_lengths,
            temperature=config.rollout.temperature,
            batch_size=config.algo.mini_batch_size,
            amp_dtype=amp_dtype,
        )
        ref_logprobs: Tensor | None = None
        if ref_model is not None:
            ref_logprobs, _ = _score_rollouts(
                ref_model,
                rollouts.tokens,
                rollouts.pad_lengths,
                temperature=config.rollout.temperature,
                batch_size=config.algo.mini_batch_size,
                amp_dtype=amp_dtype,
            )
        t1 = time.perf_counter()

        advantages = group_advantages(
            rollouts.rewards,
            normalize_std=config.algo.normalize_std,
            eps=config.algo.advantage_eps,
        )
        lr = config.current_lr(step - 1)
        update_stats = _update_step(
            model,
            optimizer,
            rollouts,
            old_logprobs=old_logprobs,
            ref_logprobs=ref_logprobs,
            advantages=advantages,
            config=config,
            lr=lr,
            amp_dtype=amp_dtype,
            perm_generator=perm_gen,
        )
        t2 = time.perf_counter()

        active_tokens = int(rollouts.mask.sum().item())
        total_rollouts_seen += rollouts.prompts_tried * rollouts.group_size
        total_tokens_seen += active_tokens
        n_tried = max(rollouts.prompts_tried, 1)
        frac_all_pass = rollouts.groups_all_pass / n_tried
        frac_all_fail = rollouts.groups_all_fail / n_tried

        if step % config.run.log_every == 0 or step == config.total_steps:
            record: dict[str, float] = {
                "reward_mean": rollouts.rewards.mean().item(),
                "reward_std": rollouts.rewards.std(unbiased=False).item(),
                "frac_all_pass": frac_all_pass,
                "frac_all_fail": frac_all_fail,
                "frac_mixed": 1.0 - frac_all_pass - frac_all_fail,
                "prompts_tried": float(rollouts.prompts_tried),
                "mean_len": rollouts.mean_completion_len,
                "active_tokens": float(active_tokens),
                "total_rollouts": float(total_rollouts_seen),
                "total_tokens": float(total_tokens_seen),
                "lr": lr,
                "rollout_s": t1 - t0,
                "update_s": t2 - t1,
                **update_stats,
            }
            if rollouts.mean_pass_len is not None:
                record["mean_pass_len"] = rollouts.mean_pass_len
            if rollouts.mean_fail_len is not None:
                record["mean_fail_len"] = rollouts.mean_fail_len
            metrics.log(step, **record)

        if eval_problems and (step % config.eval.every == 0 or step == config.total_steps):
            metrics.log(step, **_evaluate_policy(model, tokenizer, task, eval_problems, config))

        if step % config.run.checkpoint_every == 0 or step == config.total_steps:
            _save_rl_checkpoint(model, optimizer, step, config, out_dir)

    return checkpoint_path(out_dir, config.total_steps)
