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


# Shared plotting palette (from BorjaRequena/step)
RGB = tuple[float, float, float]

COLOR_ORDER: tuple[str, ...] = ("blue", "orange", "yellow", "purple", "green")
COLOR_DICT: dict[str, dict[str, RGB]] = {
    "blue": {
        "dark": (0.2745098, 0.4, 0.6),
        "medium": (0.39607843, 0.5254902, 0.71764706),
        "light": (0.65098039, 0.79215686, 0.94117647),
    },
    "orange": {
        "dark": (0.71764706, 0.36470588, 0.24313725),
        "medium": (0.88627451, 0.4627451, 0.34901961),
        "light": (1.0, 0.63921569, 0.44705882),
    },
    "yellow": {
        "dark": (0.85882353, 0.58431373, 0.18039216),
        "medium": (0.89803922, 0.68235294, 0.39607843),
        "light": (0.96470588, 0.84705882, 0.52941176),
    },
    "purple": {
        "dark": (0.6627451, 0.16078431, 0.30980392),
        "medium": (0.7372549, 0.39607843, 0.55294118),
        "light": (0.89019608, 0.38823529, 0.52941176),
    },
    "green": {
        "dark": (0.22352941, 0.46666667, 0.4549019607843137),
        "medium": (0.29803922, 0.60784314, 0.58431373),
        "light": (0.50980392, 0.76862745, 0.76470588),
    },
}

COLORS: list[RGB] = [COLOR_DICT[k]["medium"] for k in COLOR_ORDER]
COLORS_LIGHT: list[RGB] = [COLOR_DICT[k]["light"] for k in COLOR_ORDER]
COLORS_DARK: list[RGB] = [COLOR_DICT[k]["dark"] for k in COLOR_ORDER]
NEUTRAL_GRAY: RGB = (0.48, 0.50, 0.54)

STAGE_COLORS: dict[str, RGB] = {
    "Pretrain": NEUTRAL_GRAY,
    "Midtrain": COLOR_DICT["yellow"]["dark"],
    "SFT": COLOR_DICT["blue"]["medium"],
    "Vanilla GRPO": COLOR_DICT["orange"]["medium"],
    "DAPO + Dr. GRPO": COLOR_DICT["green"]["medium"],
    "CISPO": COLOR_DICT["purple"]["medium"],
}


def apply_plot_style(*, dpi: int = 130) -> None:
    """Configure matplotlib rcParams with the project's shared palette and clean axes."""
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from cycler import cycler  # noqa: PLC0415

    plt.rcParams.update(
        {
            "figure.dpi": dpi,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "lines.linewidth": 2.0,
            "axes.prop_cycle": cycler(color=COLORS),
            "font.size": 10,
        }
    )


def step_colormaps() -> dict[str, Any]:
    """Custom sequential colormaps matching the `step` palette (`blue`, `orange`, `points`)."""
    import matplotlib.colors as clr  # noqa: PLC0415

    return {
        "blue": clr.LinearSegmentedColormap.from_list(
            "step_blue",
            ["w", COLOR_DICT["blue"]["light"], COLOR_DICT["blue"]["dark"]],
            N=256,
        ),
        "orange": clr.LinearSegmentedColormap.from_list(
            "step_orange",
            ["w", COLOR_DICT["orange"]["light"], COLOR_DICT["orange"]["dark"]],
            N=256,
        ),
        "points": clr.LinearSegmentedColormap.from_list(
            "step_points",
            [
                COLOR_DICT["yellow"]["light"],
                COLOR_DICT["purple"]["light"],
                COLOR_DICT["blue"]["medium"],
            ],
            N=256,
        ),
    }
