import json
import math
from pathlib import Path

import pytest

from miniprover.analysis import load_eval, load_run, load_runs
from miniprover.training import metrics as metrics_module
from miniprover.training.metrics import MetricsLog

BATCH_SIZE, SEQ_LEN = 4, 32


def make_run(path: Path, monkeypatch: pytest.MonkeyPatch, *, lr: float = 3e-3) -> Path:
    """A run directory written the way the trainer writes it, on a fake clock."""
    path.mkdir()
    config = {"data": {"batch_size": BATCH_SIZE, "seq_len": SEQ_LEN}, "schedule": {"max_lr": lr}}
    (path / "config.json").write_text(json.dumps(config))
    clock = iter(float(t) for t in range(1000, 2000, 10))
    monkeypatch.setattr(metrics_module.time, "time", lambda: next(clock))
    log = MetricsLog(path / "log.jsonl")
    log.log(0, val_loss=3.9)
    log.log(10, loss=2.8, grad_norm=1.1, lr=lr, tok_per_s=40_000.0)
    log.log(20, loss=1.8, grad_norm=0.9, lr=lr, tok_per_s=41_000.0)
    log.log(20, val_loss=1.7)
    return path


class TestLoadRun:
    def test_one_row_per_step_merging_train_and_val_records(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        metrics = load_run(make_run(tmp_path / "run", monkeypatch)).metrics
        assert metrics["step"].tolist() == [0, 10, 20]
        assert metrics.loc[2, ["loss", "val_loss"]].tolist() == [1.8, 1.7]
        assert math.isnan(metrics.loc[1, "val_loss"])
        assert math.isnan(metrics.loc[0, "loss"])

    def test_adds_tokens_seen_and_elapsed_seconds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        metrics = load_run(make_run(tmp_path / "run", monkeypatch)).metrics
        assert metrics["tokens"].tolist() == [
            0,
            10 * BATCH_SIZE * SEQ_LEN,
            20 * BATCH_SIZE * SEQ_LEN,
        ]
        assert metrics["elapsed_s"].tolist() == [0.0, 10.0, 30.0]  # step 20's last record wins

    def test_a_step_logged_again_after_resuming_keeps_the_later_record(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = make_run(tmp_path / "run", monkeypatch)
        MetricsLog(path / "log.jsonl").log(20, loss=1.75, grad_norm=0.9, lr=3e-3, tok_per_s=1.0)
        metrics = load_run(path).metrics
        assert metrics["step"].tolist() == [0, 10, 20]
        assert metrics.loc[2, ["loss", "val_loss"]].tolist() == [1.75, 1.7]

    def test_reads_the_config_and_flattens_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = load_run(make_run(tmp_path / "pretrain_v1", monkeypatch, lr=1e-3))
        assert run.name == "pretrain_v1"
        assert run.config["schedule"]["max_lr"] == 1e-3
        assert run.flat_config()["schedule.max_lr"] == 1e-3


def test_load_runs_stacks_runs_with_a_run_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = [make_run(tmp_path / name, monkeypatch) for name in ("lr_a", "lr_b")]
    runs = load_runs(paths)
    assert runs.groupby("run").size().to_dict() == {"lr_a": 3, "lr_b": 3}


def test_load_eval_reads_eval_json_into_a_difficulty_dataframe(tmp_path: Path) -> None:
    payload = {
        "checkpoint": "runs/sft_v1/ckpt_000300.pt",
        "n_samples": 4,
        "ks": [1, 4],
        "overall": {
            "n_problems": 10,
            "pass_at_k": {"1": 0.3, "4": 0.6},
            "failure_reasons": {"bad rule": 5},
        },
        "by_difficulty": {
            "1": {"n_problems": 6, "pass_at_k": {"1": 0.5, "4": 0.8}},
            "2": {"n_problems": 4, "pass_at_k": {"1": 0.0, "4": 0.3}},
        },
    }
    report_path = tmp_path / "eval.json"
    report_path.write_text(json.dumps(payload))
    for target in (tmp_path, report_path):
        report = load_eval(target)
        assert report.pass_at_k == {1: 0.3, 4: 0.6}
        assert report.failure_reasons == {"bad rule": 5}
        assert report.by_difficulty["difficulty"].tolist() == [1, 2]
        assert report.by_difficulty["pass@1"].tolist() == [0.5, 0.0]
        assert report.by_difficulty["pass@4"].tolist() == [0.8, 0.3]
