import pytest
import torch
from torch import nn

from miniprover.model import ModelConfig, Transformer
from miniprover.training.config import OptimConfig
from miniprover.training.optim import build_optimizer, param_groups


@pytest.fixture
def model() -> Transformer:
    return Transformer(ModelConfig(vocab_size=50, d_model=64, n_layers=2))


def ids(params: list[nn.Parameter]) -> list[int]:
    return [id(p) for p in params]


class TestParamGroups:
    def test_two_groups_with_the_requested_decays(self, model: Transformer) -> None:
        groups = param_groups(model, weight_decay=0.1)
        assert [g["weight_decay"] for g in groups] == [0.1, 0.0]

    def test_matrices_are_decayed_and_vectors_are_not(self, model: Transformer) -> None:
        decay, no_decay = param_groups(model, weight_decay=0.1)
        assert decay["params"]
        assert no_decay["params"]
        assert all(p.ndim >= 2 for p in decay["params"])
        assert all(p.ndim < 2 for p in no_decay["params"])

    def test_norm_gains_are_not_decayed(self, model: Transformer) -> None:
        _, no_decay = param_groups(model, weight_decay=0.1)
        gains = [p for name, p in model.named_parameters() if "norm" in name]
        assert set(ids(gains)) <= set(ids(no_decay["params"]))

    def test_every_parameter_appears_exactly_once(self, model: Transformer) -> None:
        decay, no_decay = param_groups(model, weight_decay=0.1)
        grouped = ids(decay["params"]) + ids(no_decay["params"])
        assert len(grouped) == len(set(grouped))
        assert set(grouped) == set(ids(list(model.parameters())))

    def test_the_tied_embedding_is_decayed_once(self, model: Transformer) -> None:
        assert model.lm_head.weight is model.embed.weight
        decay, _ = param_groups(model, weight_decay=0.1)
        assert ids(decay["params"]).count(id(model.embed.weight)) == 1

    def test_frozen_parameters_are_left_out(self, model: Transformer) -> None:
        model.blocks[0].requires_grad_(False)
        frozen = {id(p) for p in model.blocks[0].parameters()}
        decay, no_decay = param_groups(model, weight_decay=0.1)
        grouped = set(ids(decay["params"]) + ids(no_decay["params"]))
        assert not grouped & frozen
        assert grouped == {id(p) for p in model.parameters() if p.requires_grad}

    def test_groups_build_an_adamw_that_steps(self, model: Transformer) -> None:
        optimizer = torch.optim.AdamW(param_groups(model, weight_decay=0.1), lr=1e-3)
        before = model.embed.weight.detach().clone()
        model(torch.randint(0, 50, (2, 8))).float().square().mean().backward()
        optimizer.step()
        assert not torch.equal(model.embed.weight, before)


class TestBuildOptimizer:
    def test_is_adamw_over_the_param_groups_with_the_configured_hyperparameters(
        self, model: Transformer
    ) -> None:
        config = OptimConfig(weight_decay=0.05, beta1=0.8, beta2=0.9, eps=1e-6)
        optimizer = build_optimizer(model, config)
        assert isinstance(optimizer, torch.optim.AdamW)
        assert [g["weight_decay"] for g in optimizer.param_groups] == [0.05, 0.0]
        for group, expected in zip(optimizer.param_groups, param_groups(model, 0.05), strict=True):
            assert ids(group["params"]) == ids(expected["params"])
            assert group["betas"] == (0.8, 0.9)
            assert group["eps"] == 1e-6
