"""Load training runs into pandas for plotting and analysis.

    run = load_run("runs/pretrain_v1")
    run.metrics.plot(x="tokens", y=["loss", "val_loss"], logx=True)

    runs = load_runs(["runs/lr1e-3", "runs/lr3e-3"])     # long format, one `run` column
    for name, metrics in runs.groupby("run"):
        plt.plot(metrics.tokens, metrics.val_loss, label=name)

Reads only what a run directory holds (config.json and log.jsonl), so it works
on a run that is still training. Needs the dev dependencies (pandas).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class Run:
    path: Path
    config: dict[str, Any]  # the resolved TrainConfig, as saved in config.json
    metrics: pd.DataFrame  # one row per logged step (see load_run)

    @property
    def name(self) -> str:
        return self.path.name

    def flat_config(self) -> dict[str, Any]:
        """The config with dotted keys, e.g. {'schedule.max_lr': 0.003, ...}."""
        flat: dict[str, Any] = pd.json_normalize(self.config, sep=".").iloc[0].to_dict()
        return flat


def load_run(path: str | Path) -> Run:
    """One row per logged step, sorted by step, with these columns:

        step                      optimizer steps taken
        loss, grad_norm, lr,      training metrics, every run.log_every steps
        tok_per_s
        val_loss                  validation loss, every run.eval_every steps (NaN elsewhere)
        tokens                    training tokens seen: step * batch_size * seq_len
        time, elapsed_s           wall-clock Unix time of the record, and seconds since the first

    A training and a validation record at the same step become one row. If a
    resumed run logged a step twice, the later record wins.
    """
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    records = pd.read_json(path / "log.jsonl", lines=True)
    metrics = records.groupby("step", as_index=False).last().sort_values("step")
    if "data" in config:
        metrics["tokens"] = (
            metrics["step"] * config["data"]["batch_size"] * config["data"]["seq_len"]
        )
    elif "total_tokens" in metrics:
        metrics["tokens"] = metrics["total_tokens"]
    if "time" in metrics:
        metrics["elapsed_s"] = metrics["time"] - metrics["time"].min()
    return Run(path=path, config=config, metrics=metrics.reset_index(drop=True))


def load_runs(paths: Iterable[str | Path]) -> pd.DataFrame:
    """Several runs stacked in long format, with a `run` column holding each directory name."""
    frames = [run.metrics.assign(run=run.name) for run in map(load_run, paths)]
    return pd.concat(frames, ignore_index=True)


@dataclass(frozen=True)
class EvalReport:
    path: Path
    metadata: dict[str, Any]
    overall: dict[str, Any]
    by_difficulty: pd.DataFrame  # columns: difficulty, n_problems, pass@1, ...

    @property
    def pass_at_k(self) -> dict[int, float]:
        return {int(k): float(v) for k, v in self.overall["pass_at_k"].items()}

    @property
    def failure_reasons(self) -> dict[str, int]:
        return {str(k): int(v) for k, v in self.overall.get("failure_reasons", {}).items()}


def load_eval(path: str | Path) -> EvalReport:
    """Load an `eval.json` written by `miniprover eval` (accepts a run dir or JSON file)."""
    file = Path(path)
    if file.is_dir():
        file = file / "eval.json"
    raw = json.loads(file.read_text())
    rows = [
        {
            "difficulty": int(diff) if diff.isdigit() else diff,
            "n_problems": group["n_problems"],
            **{f"pass@{k}": value for k, value in group["pass_at_k"].items()},
        }
        for diff, group in raw["by_difficulty"].items()
    ]
    metadata = {k: v for k, v in raw.items() if k not in {"overall", "by_difficulty"}}
    return EvalReport(
        path=file,
        metadata=metadata,
        overall=raw["overall"],
        by_difficulty=pd.DataFrame(rows),
    )
