"""`miniprover train`: train from a config file, with optional dotted overrides.

miniprover train --config configs/pretrain/base.yaml
miniprover train --config configs/pretrain/base.yaml schedule.max_lr=1e-3 run.out_dir=runs/lr1e-3
miniprover train --config configs/pretrain/smoke.yaml --print-config
miniprover train --config runs/pretrain_v1/config.json    # rerun, or resume, a run
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from omegaconf.errors import OmegaConfBaseException

from ...training.checkpoint import latest_checkpoint
from ...training.trainer import InitFromError, ResumeMismatchError, train
from ..config import load_train_config, to_yaml
from ..errors import exit_on, fail
from ..provenance import record_invocation


def run(
    *,
    config: Annotated[
        Path,
        typer.Option(
            "--config", "-c", exists=True, dir_okay=False, help="YAML or JSON config file"
        ),
    ],
    overrides: Annotated[
        list[str] | None,
        typer.Argument(help="dotted overrides, e.g. schedule.max_lr=1e-3", show_default=False),
    ] = None,
    print_config: Annotated[
        bool, typer.Option("--print-config", help="print the resolved config and exit")
    ] = False,
) -> None:
    """Train a model, or resume it: re-running with the same run.out_dir continues the run."""
    with exit_on(OmegaConfBaseException, ValueError):
        train_config = load_train_config(config, overrides or [])
    if print_config:
        typer.echo(to_yaml(train_config), nl=False)
        return

    shards = [entry.shard for entry in train_config.data.mixture]
    shards += [entry.shard for entry in train_config.data.val_shards]
    for shard in shards:
        if not Path(shard).exists():
            fail(f"{shard} not found: build it first with `miniprover build-data`")
    if (
        train_config.init_from is not None
        and latest_checkpoint(train_config.run.out_dir) is None
        and not Path(train_config.init_from).is_file()
    ):
        fail(f"{train_config.init_from} not found")
    record_invocation(train_config.run.out_dir)
    with exit_on(ResumeMismatchError, InitFromError):
        final = train(train_config)
    typer.echo(f"final checkpoint: {final}")
