import pytest
import typer

from miniprover.cli.errors import exit_on, fail


def test_fail_prints_the_message_and_exits_with_code_1(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(typer.Exit) as exit_info:
        fail("shard not found")
    assert exit_info.value.exit_code == 1
    assert capsys.readouterr().err == "error: shard not found\n"


def test_exit_on_turns_the_listed_errors_into_fail(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(typer.Exit), exit_on(KeyError, ValueError):
        raise ValueError("bad value")
    assert "bad value" in capsys.readouterr().err


def test_exit_on_lets_other_errors_through() -> None:
    with pytest.raises(RuntimeError, match="a bug"), exit_on(ValueError):
        raise RuntimeError("a bug")
