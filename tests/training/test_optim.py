"""AdamW parameter groups: matrices are decayed, vectors (norm gains) are not, and
every trainable parameter appears exactly once, the tied embedding included."""

import pytest
import torch
from torch import nn

from miniprover.model import ModelConfig, Transformer
from miniprover.training.config import OptimConfig
from miniprover.training.optim import build_optimizer, param_groups

WEIGHT_DECAY = 0.1


@pytest.fixture
def model() -> Transformer:
    return Transformer(ModelConfig(vocab_size=50, d_model=64, n_layers=2))


def ids(params: list[nn.Parameter]) -> list[int]:
    return [id(p) for p in params]


class TestParamGroups:
    def test_two_groups_decayed_then_not(self, model: Transformer) -> None:
        groups = param_groups(model, weight_decay=WEIGHT_DECAY)
        assert [g["weight_decay"] for g in groups] == [WEIGHT_DECAY, 0.0]

    def test_matrices_are_decayed_and_vectors_are_not(self, model: Transformer) -> None:
        decay, no_decay = param_groups(model, weight_decay=WEIGHT_DECAY)
        assert decay["params"]
        assert no_decay["params"]
        assert all(p.ndim >= 2 for p in decay["params"])
        assert all(p.ndim < 2 for p in no_decay["params"])

    def test_norm_gains_are_not_decayed(self, model: Transformer) -> None:
        _, no_decay = param_groups(model, weight_decay=WEIGHT_DECAY)
        gains = [p for name, p in model.named_parameters() if "norm" in name]
        assert set(ids(gains)) <= set(ids(no_decay["params"]))

    def test_every_parameter_appears_exactly_once(self, model: Transformer) -> None:
        decay, no_decay = param_groups(model, weight_decay=WEIGHT_DECAY)
        grouped = ids(decay["params"]) + ids(no_decay["params"])
        assert len(grouped) == len(set(grouped))
        assert set(grouped) == set(ids(list(model.parameters())))

    def test_the_tied_embedding_is_decayed_once(self, model: Transformer) -> None:
        assert model.lm_head.weight is model.embed.weight
        decay, _ = param_groups(model, weight_decay=WEIGHT_DECAY)
        assert ids(decay["params"]).count(id(model.embed.weight)) == 1

    def test_frozen_parameters_are_left_out(self, model: Transformer) -> None:
        model.blocks[0].requires_grad_(False)
        frozen = {id(p) for p in model.blocks[0].parameters()}
        decay, no_decay = param_groups(model, weight_decay=WEIGHT_DECAY)
        grouped = set(ids(decay["params"]) + ids(no_decay["params"]))
        assert not grouped & frozen
        assert grouped == {id(p) for p in model.parameters() if p.requires_grad}

    def test_groups_build_an_adamw_that_steps(self, model: Transformer) -> None:
        optimizer = torch.optim.AdamW(param_groups(model, weight_decay=WEIGHT_DECAY), lr=1e-3)
        before = model.embed.weight.detach().clone()
        tokens = torch.randint(0, model.config.vocab_size, (2, 8))
        model(tokens).float().square().mean().backward()
        optimizer.step()
        assert not torch.equal(model.embed.weight, before)


class TestBuildOptimizer:
    def test_is_adamw_over_the_param_groups_with_the_configured_hyperparameters(
        self, model: Transformer
    ) -> None:
        config = OptimConfig(weight_decay=0.05, beta1=0.8, beta2=0.9, eps=1e-6)
        optimizer = build_optimizer(model, config)
        assert isinstance(optimizer, torch.optim.AdamW)
        expected_groups = param_groups(model, config.weight_decay)
        for group, expected in zip(optimizer.param_groups, expected_groups, strict=True):
            assert ids(group["params"]) == ids(expected["params"])
            assert group["weight_decay"] == expected["weight_decay"]
            assert group["betas"] == (config.beta1, config.beta2)
            assert group["eps"] == config.eps
