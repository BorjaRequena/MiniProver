import subprocess
import sys

from typer.testing import CliRunner

from miniprover.cli import app


def test_help_lists_every_command() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "build-data" in result.output
    assert "train" in result.output
    assert "eval" in result.output


def test_an_unknown_command_is_a_usage_error() -> None:
    assert CliRunner().invoke(app, ["pretrain"]).exit_code == 2


def test_python_dash_m_runs_the_app() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "miniprover", "--help"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0
    assert "build-data" in result.stdout
