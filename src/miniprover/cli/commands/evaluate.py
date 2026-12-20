"""`miniprover eval`: evaluate a checkpoint's pass@k on test-split theorems.

miniprover eval --checkpoint runs/sft_v1/ckpt_000300.pt
miniprover eval --checkpoint runs/midtrain_v1/ckpt_000300.pt --format plain
miniprover eval --checkpoint runs/sft_v1/ckpt_000300.pt --temperature 0 --n-samples 1 --out runs/sft_v1/eval_greedy.json
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Annotated

import typer

from ...eval import (
    ModelCompleter,
    PromptFormat,
    SamplingConfig,
    evaluate_problems,
    make_scorer,
    resolve_ks,
    sample_eval_problems,
    save_eval,
)
from ...tasks.rewrite import RewriteTask
from ...tokenizer import CharTokenizer
from ...training.checkpoint import load_model
from ...training.trainer import resolve_device
from ..errors import exit_on
from ..parsing import parse_ks


def run(
    *,
    checkpoint: Annotated[
        Path,
        typer.Option("--checkpoint", "-c", exists=True, dir_okay=False, help="checkpoint .pt file"),
    ],
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="output JSON path (default: <checkpoint dir>/eval.json)"),
    ] = None,
    n_problems: Annotated[int, typer.Option(min=1, help="test theorems to evaluate")] = 120,
    n_samples: Annotated[int, typer.Option(min=1, help="samples drawn per theorem")] = 16,
    ks: Annotated[
        str | None,
        typer.Option(help="comma-separated k values for pass@k, e.g. 1,4,8,16"),
    ] = None,
    temperature: Annotated[
        float, typer.Option(min=0.0, help="sampling temperature (0=greedy)")
    ] = 0.8,
    top_k: Annotated[int | None, typer.Option(min=1, help="top-k truncation")] = None,
    top_p: Annotated[
        float | None, typer.Option(help="nucleus sampling threshold in (0, 1]")
    ] = None,
    max_new_tokens: Annotated[int, typer.Option(min=1, help="generation budget per sample")] = 300,
    batch_size: Annotated[int, typer.Option(min=1, help="parallel generations per GPU batch")] = 64,
    prompt_format: Annotated[
        PromptFormat, typer.Option("--format", help="chat (SFT/RL) or plain (pretrain/midtrain)")
    ] = "chat",
    max_steps: Annotated[int, typer.Option(min=1, help="task difficulty (max proof length)")] = 6,
    problem_seed: Annotated[int, typer.Option(help="seed for sampling test theorems")] = 0,
    seed: Annotated[int, typer.Option(help="seed for token sampling")] = 0,
    device: Annotated[str, typer.Option(help="auto, cuda, mps, or cpu")] = "auto",
) -> None:
    """Evaluate a checkpoint's unbiased pass@k by proof difficulty and save results to JSON."""
    with exit_on(ValueError):
        resolved_ks = resolve_ks(n_samples, None if ks is None else parse_ks(ks))
        sampling = SamplingConfig(
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            seed=seed,
            prompt_format=prompt_format,
        )
        sampling.validate_n_samples(n_samples)
        task = RewriteTask(max_steps=max_steps)
        problems = sample_eval_problems(task, n_problems, seed=problem_seed)
        model = load_model(checkpoint, device=resolve_device(device))
        completer = ModelCompleter(model, CharTokenizer(), sampling)
        summary = evaluate_problems(
            problems,
            completer=completer,
            prompt_fn=task.prompt,
            score_fn=make_scorer(task),
            difficulty_fn=lambda theorem: len(theorem.proof),
            n_samples=n_samples,
            ks=resolved_ks,
        )

    out_path = save_eval(
        out if out is not None else checkpoint.parent / "eval.json",
        summary,
        metadata={
            "checkpoint": str(checkpoint),
            "task": task.name,
            "task_config": dataclasses.asdict(task),
            "split": "test",
            "n_problems": n_problems,
            "problem_seed": problem_seed,
            "sampling": dataclasses.asdict(sampling),
        },
    )

    scores = "  ".join(f"pass@{k}={summary.overall.pass_at_k[k]:.1%}" for k in summary.ks)
    typer.echo(f"{checkpoint}: {scores} (n={n_problems} x {n_samples}) -> {out_path}")
    for diff, group in summary.by_difficulty.items():
        diff_scores = "  ".join(f"pass@{k}={group.pass_at_k[k]:.1%}" for k in summary.ks)
        typer.echo(f"  len={diff} (n={group.n_problems:3d}): {diff_scores}")
