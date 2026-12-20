"""Everything that changes while training, and so everything a checkpoint holds."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ..model import ModelConfig, Transformer


@dataclass
class TrainState:
    model: Transformer
    optimizer: torch.optim.Optimizer
    rng: np.random.Generator  # draws the training batches
    step: int = 0  # optimizer steps taken

    def state_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "model_config": dataclasses.asdict(self.model.config),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "numpy_rng": self.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore in place: objects holding a reference to the model, the
        optimizer or the generator keep seeing the live ones."""
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        self.step = state["step"]

    def load_weights(self, state: dict[str, Any], *, load_optimizer: bool = True) -> int | None:
        """Load weights (and optionally optimizer state) for branching a new run.

        Leaves `step` and RNG state untouched. Returns the parent checkpoint's
        step if present.
        """
        saved_model = state.get("model_config")
        if not isinstance(saved_model, dict) or ModelConfig(**saved_model) != self.model.config:
            raise ValueError("checkpoint was written by a different model config")
        if "model" not in state:
            raise KeyError("missing 'model' weights")
        if load_optimizer and "optimizer" not in state:
            raise KeyError("missing 'optimizer' state")
        self.model.load_state_dict(state["model"])
        if load_optimizer:
            self.optimizer.load_state_dict(state["optimizer"])
        parent_step = state.get("step")
        return parent_step if isinstance(parent_step, int) else None
