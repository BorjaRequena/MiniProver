"""`miniprover rl`: RL post-training (GRPO / Dr. GRPO / DAPO / CISPO) from a YAML config.

miniprover rl --config configs/rl/grpo.yaml
miniprover rl --config configs/rl/dapo.yaml algo.clip_high=0.3 run.out_dir=runs/dapo_hi
miniprover rl --config configs/rl/cispo.yaml --print-config
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from omegaconf.errors import OmegaConfBaseException

from ...rl.trainer import train_rl
from ..config import load_rl_config, to_yaml
from ..errors import exit_on, fail
from ..provenance import record_invocation


def run(
    *,
    config: Annotated[
        Path,
        typer.Option(
            "--config", "-c", exists=True, dir_okay=False, help="YAML or JSON RL config file"
        ),
    ],
    overrides: Annotated[
        list[str] | None,
        typer.Argument(help="dotted overrides, e.g. algo.kl_coef=0.04", show_default=False),
    ] = None,
    print_config: Annotated[
        bool, typer.Option("--print-config", help="print the resolved RL config and exit")
    ] = False,
) -> None:
    """Run RL post-training from an SFT checkpoint using GRPO, Dr. GRPO, DAPO, or CISPO."""
    with exit_on(OmegaConfBaseException, ValueError):
        rl_config = load_rl_config(config, overrides or [])
    if print_config:
        typer.echo(to_yaml(rl_config), nl=False)
        return

    if not Path(rl_config.init_from).is_file():
        fail(f"{rl_config.init_from} not found")
    record_invocation(rl_config.run.out_dir)
    final = train_rl(rl_config)
    typer.echo(f"final checkpoint: {final}")
