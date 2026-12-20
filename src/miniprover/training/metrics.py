"""Metrics: a JSONL record per report, and a tokens-per-second meter."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_FORMATS = {"loss": ".4f", "lr": ".2e", "grad_norm": ".3f", "tok_per_s": ",.0f"}


def _format_spec(name: str) -> str:
    if name in _FORMATS:
        return _FORMATS[name]
    if name.endswith("_loss"):
        return ".4f"
    return ".4g"


class MetricsLog:
    """Appends one JSON object per call to a .jsonl file, and logs it as a readable line.

    The file is the record for analysis (see `miniprover.analysis`). Each object
    also carries the wall-clock `time` in Unix seconds. The log line is for
    whoever watches the run.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    def log(self, step: int, **metrics: float) -> None:
        record = {"step": step, "time": time.time(), **metrics}
        with self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        parts = [f"step {step:6d}"]
        parts += [f"{k} {v:{_format_spec(k)}}" for k, v in metrics.items()]
        logger.info(" | ".join(parts))


class Throughput:
    """Tokens per second since the last reading or reset.

    On an asynchronous device (cuda, mps) the clock only means something if the
    device has caught up, e.g. after a `.item()`, before `rate()` is read.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._start = time.perf_counter()
        self._tokens = 0

    def add(self, n_tokens: int) -> None:
        self._tokens += n_tokens

    def rate(self) -> float:
        rate = self._tokens / (time.perf_counter() - self._start)
        self.reset()
        return rate
