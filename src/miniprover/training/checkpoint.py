"""Checkpoint files: naming, atomic writes, safe loads.

What goes in a checkpoint is decided by the trainer (`TrainState.state_dict`
plus the train config); this module only moves dictionaries to and from disk.
Files are named by step (ckpt_000200.pt), so checkpoints from the stable phase
of a WSD run stay available to branch a decay from.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ..model import ModelConfig, Transformer


def checkpoint_path(out_dir: str | Path, step: int) -> Path:
    return Path(out_dir) / f"ckpt_{step:06d}.pt"


def latest_checkpoint(out_dir: str | Path) -> Path | None:
    """The checkpoint with the most steps in `out_dir`, or None if there is none."""
    paths = sorted(Path(out_dir).glob("ckpt_*.pt"))
    return paths[-1] if paths else None


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write atomically: a crash mid-write leaves the previous file intact, never half of one."""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load onto CPU. weights_only=True refuses to unpickle arbitrary code."""
    payload: dict[str, Any] = torch.load(Path(path), map_location="cpu", weights_only=True)
    return payload


def load_model(path: str | Path, device: torch.device | str = "cpu") -> Transformer:
    """Rebuild a model from a checkpoint alone, in eval mode."""
    payload = load_checkpoint(path)
    model = Transformer(ModelConfig(**payload["model_config"]))
    model.load_state_dict(payload["model"])
    return model.to(device).eval()
