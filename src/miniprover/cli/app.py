"""The root command: registers the subcommands and configures logging once."""

from __future__ import annotations

import logging
from typing import Annotated, Literal

import typer

from .commands import build_data, evaluate, rl, train

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]

app = typer.Typer(
    name="miniprover",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.command("build-data")(build_data.run)
app.command("train")(train.run)
app.command("rl")(rl.run)
app.command("eval")(evaluate.run)


@app.callback()
def configure(
    log_level: Annotated[LogLevel, typer.Option(help="logging verbosity")] = "INFO",
) -> None:
    """Train a small Lean-inspired theorem prover from scratch."""
    logging.basicConfig(level=log_level, format="%(message)s")


def main() -> None:
    app()
