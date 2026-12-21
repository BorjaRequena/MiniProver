"""Config files and dotted overrides -> a validated `TrainConfig`.

A training config is assembled in layers, later layers overriding earlier ones:

    TrainConfig defaults  <-  vocab_size from the tokenizer  <-  config file
    (after the files it imports)  <-  dotted overrides (schedule.max_lr=1e-3)

The schema is the dataclass, so a typo in a key, a value of the wrong type, or
a missing required field fails here, before anything is trained. OmegaConf is
an implementation detail of this module: nothing else imports it.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from ..rl.config import RLConfig
from ..tokenizer import CharTokenizer
from ..training.config import TrainConfig, normalize_config_dict


def load_train_config(path: str | Path, overrides: Sequence[str] = ()) -> TrainConfig:
    """Merge a YAML (or JSON) config file and dotted overrides onto `TrainConfig`.

    A file may list other files under `import:`, resolved relative to it and
    merged before it. A run's saved config.json is a valid input, which reruns it.

    Raises:
        omegaconf.errors.OmegaConfBaseException: A key, type or required value is wrong
        ValueError: The values are well-typed but inconsistent (a dataclass check failed)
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


def load_rl_config(path: str | Path, overrides: Sequence[str] = ()) -> RLConfig:
    """Merge a YAML (or JSON) config file and dotted overrides onto `RLConfig`."""
    merged = OmegaConf.merge(
        OmegaConf.structured(RLConfig),
        *_load_with_imports(Path(path), normalize=False),
        OmegaConf.from_dotlist(list(overrides)),
    )
    config = OmegaConf.to_object(merged)
    assert isinstance(config, RLConfig)
    return config


def to_yaml(config: TrainConfig | RLConfig) -> str:
    return OmegaConf.to_yaml(OmegaConf.structured(config))


def _load_with_imports(
    path: Path, seen: tuple[Path, ...] = (), *, normalize: bool = True
) -> list[DictConfig]:
    """The file's imports, depth first, followed by the file itself."""
    path = path.resolve()
    if path in seen:
        raise ValueError(f"import cycle: {' -> '.join(map(str, (*seen, path)))}")
    loaded = OmegaConf.load(path)
    if not isinstance(loaded, DictConfig):
        raise TypeError(f"{path} must contain a mapping at the top level")
    imports: list[Any] = list(loaded.pop("import", []))
    configs = [
        c
        for name in imports
        for c in _load_with_imports(path.parent / name, (*seen, path), normalize=normalize)
    ]
    container = OmegaConf.to_container(loaded, resolve=False)
    if not isinstance(container, dict):
        raise TypeError(f"{path} must contain a mapping at the top level")
    raw: dict[str, Any] = {str(key): value for key, value in container.items()}
    return [*configs, OmegaConf.create(normalize_config_dict(raw) if normalize else raw)]
