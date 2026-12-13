"""The edge between the shell and the library: count parsing, config loading,
and a record of each invocation. Library code never imports this module.

A training config is assembled in layers, later layers overriding earlier ones:

    TrainConfig defaults  <-  vocab_size from the tokenizer  <-  YAML file
    (and the files it imports)  <-  dotted overrides (schedule.max_lr=1e-3)

The schema is the dataclass, so a typo in a key, a value of the wrong type, or
a missing required field fails here, before anything is trained.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from .tokenizer import CharTokenizer
from .training.config import TrainConfig

UNITS = {"K": 10**3, "M": 10**6, "G": 10**9}


def parse_count(text: str) -> int:
    """'200M' -> 200_000_000. Also accepts K, G and plain integers."""
    text = text.strip().upper()
    if text and text[-1] in UNITS:
        return int(float(text[:-1]) * UNITS[text[-1]])
    return int(text)


def load_train_config(path: str | Path, overrides: Sequence[str] = ()) -> TrainConfig:
    """Merge a YAML (or JSON) config file and dotted overrides onto `TrainConfig`.

    A file may list other files under `import:`, resolved relative to it and
    merged before it. A run's saved config.json is a valid input, which reruns it.
    """
    merged = OmegaConf.merge(
        OmegaConf.structured(TrainConfig),
        {"model": {"vocab_size": CharTokenizer().vocab_size}},
        *_load_with_imports(Path(path)),
        OmegaConf.from_dotlist(list(overrides)),
    )
    config = OmegaConf.to_object(merged)
    assert isinstance(config, TrainConfig)
    return config


def to_yaml(config: TrainConfig) -> str:
    return OmegaConf.to_yaml(OmegaConf.structured(config))


def record_invocation(out_dir: str | Path) -> None:
    """Append when, how and from which commit this run was launched to invocations.jsonl.

    A run directory accumulates one line per launch, resumptions included, so
    every checkpoint can be traced back to the code that produced it.
    """
    record = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "argv": sys.argv,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
    }
    path = Path(out_dir) / "invocations.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def _load_with_imports(path: Path, seen: tuple[Path, ...] = ()) -> list[DictConfig]:
    """The file's imports, depth first, followed by the file itself."""
    path = path.resolve()
    if path in seen:
        raise ValueError(f"import cycle: {' -> '.join(map(str, (*seen, path)))}")
    loaded = OmegaConf.load(path)
    if not isinstance(loaded, DictConfig):
        raise TypeError(f"{path} must contain a mapping at the top level")
    imports: list[Any] = list(loaded.pop("import", []))
    configs = [c for name in imports for c in _load_with_imports(path.parent / name, (*seen, path))]
    return [*configs, loaded]


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()
