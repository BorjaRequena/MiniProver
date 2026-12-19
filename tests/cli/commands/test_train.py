import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from miniprover.cli import app
from miniprover.data.build import build_shard
from miniprover.tasks.rewrite.task import RewriteTask


@pytest.fixture(scope="module")
def shards(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("shards")
    task = RewriteTask()
    return (
        build_shard(task, "pretrain", 20_000, root / "train", seed=0),
        build_shard(task, "pretrain", 5_000, root / "val", seed=1),
    )


@pytest.fixture
def config(shards: tuple[Path, Path], tmp_path: Path) -> Path:
    """A 4-step CPU run of a tiny model. JSON is valid YAML."""
    fields: dict[str, Any] = {
        "model": {"d_model": 32, "n_layers": 2, "n_heads": 2, "n_kv_heads": 1, "max_seq_len": 64},
        "data": {
            "train_shard": str(shards[0]),
            "val_shard": str(shards[1]),
            "batch_size": 4,
            "seq_len": 32,
        },
        "schedule": {"total_steps": 4, "warmup_steps": 1, "decay_steps": 1},
        "run": {
            "out_dir": str(tmp_path / "run"),
            "device": "cpu",
            "log_every": 2,
            "eval_every": 2,
            "eval_batches": 1,
            "checkpoint_every": 4,
        },
        "precision": "float32",
    }
    path = tmp_path / "tiny.yaml"
    path.write_text(json.dumps(fields))
    return path


def train(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(app, ["train", *args])
    return result.exit_code, result.output


def test_trains_and_records_the_launch(config: Path, tmp_path: Path) -> None:
    code, output = train("--config", str(config))
    assert code == 0
    run = tmp_path / "run"
    assert f"final checkpoint: {run / 'ckpt_000004.pt'}" in output
    assert (run / "config.json").exists()
    assert len((run / "invocations.jsonl").read_text().splitlines()) == 1


def test_print_config_shows_the_overrides_and_trains_nothing(config: Path, tmp_path: Path) -> None:
    code, output = train("--config", str(config), "seed=7", "--print-config")
    assert code == 0
    assert "seed: 7\n" in output
    assert not (tmp_path / "run").exists()


def test_an_invalid_override_is_a_one_line_error(config: Path) -> None:
    code, output = train("--config", str(config), "schedule.max_l=1e-3")
    assert code == 1
    assert output.startswith("error: Key 'max_l' not in 'ScheduleConfig'")


def test_a_missing_shard_points_to_build_data(config: Path, tmp_path: Path) -> None:
    fields = json.loads(config.read_text())
    fields["data"]["train_shard"] = str(tmp_path / "nope.npy")
    missing = tmp_path / "missing.yaml"
    missing.write_text(json.dumps(fields))
    code, output = train("--config", str(missing))
    assert code == 1
    assert "miniprover build-data" in output


def test_resuming_with_a_different_config_is_a_one_line_error(config: Path) -> None:
    assert train("--config", str(config))[0] == 0
    code, output = train("--config", str(config), "schedule.max_lr=1e-2")
    assert code == 1
    assert "changed fields: ['schedule.max_lr']" in output


def test_a_missing_config_file_is_a_usage_error(tmp_path: Path) -> None:
    code, _ = train("--config", str(tmp_path / "missing.yaml"))
    assert code == 2


def test_a_missing_init_from_checkpoint_is_a_one_line_error(config: Path, tmp_path: Path) -> None:
    missing = tmp_path / "missing.pt"
    code, output = train("--config", str(config), f"init_from={missing}")
    assert code == 1
    assert output.startswith(f"error: {missing} not found")
