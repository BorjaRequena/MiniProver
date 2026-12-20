"""Metrics: MetricsLog appends one JSON object per call and logs it readably;
Throughput reports tokens per second over the window since its last reading or reset.

Throughput tests run on a fake clock, so elapsed times are exact and expected
rates can be written as tokens / seconds.
"""

import json
import logging
from pathlib import Path

import pytest

from miniprover.training import metrics
from miniprover.training.metrics import MetricsLog, Throughput


class FakeClock:
    """Stands in for time.perf_counter; only moves when told to."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr(metrics.time, "perf_counter", fake)
    return fake


class TestMetricsLog:
    def test_appends_one_timestamped_json_object_per_call(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "log.jsonl"
        loss, lr, val_loss, now = 2.5, 1e-3, 2.0, 1_700_000_000.0
        monkeypatch.setattr(metrics.time, "time", lambda: now)

        log = MetricsLog(path)
        log.log(1, loss=loss, lr=lr)
        log.log(2, val_loss=val_loss)

        records = [json.loads(line) for line in path.read_text().splitlines()]
        assert records == [
            {"step": 1, "time": now, "loss": loss, "lr": lr},
            {"step": 2, "time": now, "val_loss": val_loss},
        ]

    def test_logs_a_readable_line(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        # the expected line is spelled out because its format is what is being specified:
        # the step padded to 6, losses to 4 decimals, throughput with thousands separators
        with caplog.at_level(logging.INFO, logger=metrics.__name__):
            MetricsLog(tmp_path / "log.jsonl").log(
                10, loss=1.23456, sft_val_loss=0.2, tok_per_s=39123.4
            )
        assert caplog.messages == [
            "step     10 | loss 1.2346 | sft_val_loss 0.2000 | tok_per_s 39,123"
        ]


class TestThroughput:
    def test_rate_is_tokens_over_elapsed_seconds(self, clock: FakeClock) -> None:
        tokens_per_batch, elapsed = [300, 100], 2.0
        meter = Throughput()
        for n_tokens in tokens_per_batch:
            meter.add(n_tokens)
        clock.advance(elapsed)
        assert meter.rate() == pytest.approx(sum(tokens_per_batch) / elapsed)

    def test_reading_the_rate_starts_a_new_window(self, clock: FakeClock) -> None:
        meter = Throughput()
        meter.add(1000)
        clock.advance(1.0)
        meter.rate()

        tokens, elapsed = 50, 0.5
        meter.add(tokens)
        clock.advance(elapsed)
        assert meter.rate() == pytest.approx(tokens / elapsed)

    def test_reset_discards_tokens_and_time(self, clock: FakeClock) -> None:
        meter = Throughput()
        meter.add(1000)
        clock.advance(10.0)
        meter.reset()

        tokens, elapsed = 30, 1.0
        meter.add(tokens)
        clock.advance(elapsed)
        assert meter.rate() == pytest.approx(tokens / elapsed)
