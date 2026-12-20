"""TrainState: its state dict holds everything that changes during training, and
loading one restores model, optimizer, generator and step in place."""

import dataclasses

import numpy as np
import pytest
import torch

from miniprover.model import ModelConfig, Transformer
from miniprover.training.config import OptimConfig
from miniprover.training.optim import build_optimizer
from miniprover.training.state import TrainState

TINY = ModelConfig(vocab_size=50, d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, max_seq_len=64)


def fresh_state(seed: int) -> TrainState:
    torch.manual_seed(seed)
    model = Transformer(TINY)
    return TrainState(
        model=model,
        optimizer=build_optimizer(model, OptimConfig()),
        rng=np.random.default_rng(seed),
    )


def advance(state: TrainState) -> None:
    """One optimizer step and one draw, so every part of the state has moved."""
    tokens = torch.randint(0, TINY.vocab_size, (2, 8))
    state.model(tokens).float().square().mean().backward()
    for group in state.optimizer.param_groups:
        group["lr"] = 1e-3
    state.optimizer.step()
    state.optimizer.zero_grad()
    state.rng.random()
    state.step += 1


class TestTrainState:
    def test_load_state_dict_restores_every_part(self) -> None:
        source = fresh_state(seed=0)
        advance(source)
        target = fresh_state(seed=1)
        target_rng = target.rng

        target.load_state_dict(source.state_dict())

        assert target.step == source.step
        assert target.rng is target_rng  # restored in place, so references stay live
        assert target.rng.random() == source.rng.random()
        for a, b in zip(source.model.parameters(), target.model.parameters(), strict=True):
            assert torch.equal(a, b)
        torch.testing.assert_close(
            target.optimizer.state_dict()["state"], source.optimizer.state_dict()["state"]
        )

    def test_state_dict_carries_the_model_config(self) -> None:
        assert fresh_state(seed=0).state_dict()["model_config"] == dataclasses.asdict(TINY)

    def test_load_weights_copies_weights_and_optimizer_without_touching_step_or_rng(self) -> None:
        source = fresh_state(seed=0)
        advance(source)
        target = fresh_state(seed=1)
        expected_draw = fresh_state(seed=1).rng.random()

        parent_step = target.load_weights(source.state_dict(), load_optimizer=True)

        assert parent_step == source.step
        assert target.step == 0
        assert target.rng.random() == expected_draw
        for a, b in zip(source.model.parameters(), target.model.parameters(), strict=True):
            assert torch.equal(a, b)
        torch.testing.assert_close(
            target.optimizer.state_dict()["state"], source.optimizer.state_dict()["state"]
        )

    def test_load_weights_can_skip_optimizer_and_rejects_mismatched_model(self) -> None:
        source = fresh_state(seed=0)
        advance(source)
        target = fresh_state(seed=1)

        target.load_weights(source.state_dict(), load_optimizer=False)
        assert target.optimizer.state_dict()["state"] == {}

        wider = dataclasses.replace(TINY, d_model=64, n_heads=4, n_kv_heads=2)
        bad = source.state_dict() | {"model_config": dataclasses.asdict(wider)}
        with pytest.raises(ValueError, match="different model config"):
            target.load_weights(bad)
