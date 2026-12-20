import json
from pathlib import Path

from typer.testing import CliRunner

from miniprover.cli import app
from miniprover.data.build import load_mask, load_shard


def build(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(app, ["build-data", *args])
    return result.exit_code, result.output


def test_writes_the_shard_and_its_metadata(tmp_path: Path) -> None:
    out = tmp_path / "midtrain"
    code, output = build(
        "--kind", "midtrain", "--tokens", "2K", "--out", str(out), "--seed", "3", "--max-steps", "4"
    )
    assert code == 0
    tokens = load_shard(out.with_suffix(".npy"))
    assert len(tokens) >= 2_000
    assert f"wrote {len(tokens):,} tokens" in output
    metadata = json.loads(out.with_suffix(".json").read_text())
    assert (metadata["kind"], metadata["seed"], metadata["task_config"]["max_steps"]) == (
        "midtrain",
        3,
        4,
    )


def test_an_invalid_output_name_is_a_one_line_error(tmp_path: Path) -> None:
    code, output = build("--kind", "pretrain", "--tokens", "1K", "--out", str(tmp_path / "x.npy"))
    assert code == 1
    assert "error: out_path must be a name without an extension" in output


def test_sft_writes_the_companion_mask_shard(tmp_path: Path) -> None:
    out = tmp_path / "sft"
    code, _ = build("--kind", "sft", "--tokens", "2K", "--out", str(out), "--seed", "1")
    assert code == 0
    tokens = load_shard(out.with_suffix(".npy"))
    mask = load_mask(out.with_suffix(".npy"))
    assert mask is not None
    assert mask.shape == tokens.shape


def test_an_unknown_kind_is_a_usage_error(tmp_path: Path) -> None:
    code, _ = build("--kind", "rl", "--tokens", "1K", "--out", str(tmp_path / "x"))
    assert code == 2
