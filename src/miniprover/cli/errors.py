"""Expected errors become a one-line message and exit code 1; anything else keeps
its traceback, because it is a bug rather than a mistake in the input."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import NoReturn

import typer


def fail(message: str) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(1)


@contextmanager
def exit_on(*errors: type[Exception]) -> Generator[None]:
    """Turn the listed exception types, raised inside the block, into `fail`."""
    try:
        yield
    except errors as e:
        fail(str(e))
