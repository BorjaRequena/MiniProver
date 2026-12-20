import dataclasses
import json
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from miniprover.cli import app
from miniprover.model import ModelConfig, Transformer
from miniprover.training.checkpoint import save_checkpoint

TINY = ModelConfig(vocab_size=50, d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, max_seq_len=128)


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    torch.manual_seed(0)
    model = Transformer(TINY)
    payload = {"model_config": dataclasses.asdict(TINY), "model": model.state_dict()}
    return save_checkpoint(tmp_path / "ckpt_000010.pt", payload)


def run_eval(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(app, ["eval", *args])
    return result.exit_code, result.output


def test_evaluates_a_checkpoint_and_writes_eval_json_to_run_dir(checkpoint: Path) -> None:
    code, output = run_eval(
        "--checkpoint",
        str(checkpoint),
        "--n-problems",
        "4",
        "--n-samples",
        "2",
        "--ks",
        "1,2",
        "--max-new-tokens",
        "16",
        "--batch-size",
        "4",
        "--device",
        "cpu",
    )
    assert code == 0, output
    report_path = checkpoint.parent / "eval.json"
    assert report_path.exists()
    data = json.loads(report_path.read_text())
    assert data["n_problems"] == 4
    assert data["n_samples"] == 2
    assert data["ks"] == [1, 2]
    assert set(data["overall"]["pass_at_k"]) == {"1", "2"}
    assert "pass@1=" in output


def test_greedy_with_multiple_samples_fails_before_loading_checkpoint(tmp_path: Path) -> None:
    # A non-checkpoint dummy file proves validation fails fast before torch.load runs.
    dummy = tmp_path / "not_a_ckpt.pt"
    dummy.write_text("not a checkpoint")
    code, output = run_eval(
        "--checkpoint",
        str(dummy),
        "--n-samples",
        "2",
        "--temperature",
        "0",
    )
    assert code == 1
    assert output.startswith("error: greedy decoding")


def test_k_exceeding_n_samples_is_a_one_line_error(checkpoint: Path) -> None:
    code, output = run_eval(
        "--checkpoint",
        str(checkpoint),
        "--n-problems",
        "2",
        "--n-samples",
        "2",
        "--ks",
        "1,4",
        "--max-new-tokens",
        "8",
        "--device",
        "cpu",
    )
    assert code == 1
    assert output.startswith("error: every k")
