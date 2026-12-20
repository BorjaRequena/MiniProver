"""`miniprover build-data`: pre-generate a token shard.

miniprover build-data --kind pretrain --tokens 40M --out shards/pretrain --workers 8
miniprover build-data --kind pretrain --tokens 1M --seed 1 --out shards/pretrain_val
miniprover build-data --kind midtrain --tokens 1M --split test --out shards/midtrain_val
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from ...data.build import ShardKind, build_shard, load_shard
from ...tasks import Split
from ...tasks.rewrite import RewriteTask
from ..errors import exit_on
from ..parsing import parse_count


def run(
    *,
    kind: Annotated[ShardKind, typer.Option(help="which documents to generate")],
    tokens: Annotated[
        int, typer.Option(parser=parse_count, metavar="COUNT", help="at least this many, e.g. 40M")
    ],
    out: Annotated[
        Path,
        typer.Option(
            help="name without extension: writes <out>.npy, <out>.json (and <out>_mask.npy for sft)"
        ),
    ],
    split: Annotated[Split, typer.Option(help="which theorems (pretrain ignores it)")] = "train",
    seed: Annotated[int, typer.Option()] = 0,
    workers: Annotated[int, typer.Option(min=1, help="generator processes")] = 1,
    max_steps: Annotated[int, typer.Option(min=1, help="task difficulty")] = 6,
) -> None:
    """Pre-generate a token shard for pre-training, mid-training, or SFT."""
    task = RewriteTask(max_steps=max_steps)
    with exit_on(ValueError):
        path = build_shard(task, kind, tokens, out, seed=seed, split=split, workers=workers)
    typer.echo(f"wrote {len(load_shard(path)):,} tokens to {path}")
