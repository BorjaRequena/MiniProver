"""Checkpoint files: named by zero-padded step, written atomically, loaded with
weights_only (refusing arbitrary pickled objects), and enough to rebuild a model."""

import dataclasses
import pickle
from pathlib import Path

import pytest
import torch

from miniprover.model import ModelConfig, Transformer
from miniprover.training.checkpoint import (
    checkpoint_path,
    latest_checkpoint,
    load_checkpoint,
    load_model,
    save_checkpoint,
)

TINY = ModelConfig(vocab_size=50, d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, max_seq_len=64)


class Opaque:
    """Any class outside torch's allowlist: weights_only loading must refuse it."""


class TestPaths:
    def test_names_files_by_zero_padded_step(self, tmp_path: Path) -> None:
        # the format is the specification: six digits, so files sort in step order
        assert checkpoint_path(tmp_path, 200) == tmp_path / "ckpt_000200.pt"

    def test_latest_is_the_highest_step(self, tmp_path: Path) -> None:
        steps = [20, 1000, 300]  # unpadded, "20" would sort after "1000"
        for step in steps:
            save_checkpoint(checkpoint_path(tmp_path, step), {"step": step})
        assert latest_checkpoint(tmp_path) == checkpoint_path(tmp_path, max(steps))

    def test_latest_is_none_without_checkpoints(self, tmp_path: Path) -> None:
        assert latest_checkpoint(tmp_path) is None


class TestSaveLoad:
    def test_round_trips_a_payload_and_leaves_no_temporary_file(self, tmp_path: Path) -> None:
        payload = {"step": 3, "weights": torch.arange(4.0), "config": {"lr": 1e-3}}
        path = save_checkpoint(checkpoint_path(tmp_path, payload["step"]), payload)
        loaded = load_checkpoint(path)
        assert loaded.keys() == payload.keys()
        assert loaded["step"] == payload["step"]
        assert loaded["config"] == payload["config"]
        assert torch.equal(loaded["weights"], payload["weights"])
        assert list(tmp_path.iterdir()) == [path]

    def test_refuses_to_unpickle_arbitrary_objects(self, tmp_path: Path) -> None:
        path = save_checkpoint(tmp_path / "evil.pt", {"payload": Opaque()})
        with pytest.raises(pickle.UnpicklingError):
            load_checkpoint(path)


class TestLoadModel:
    def test_rebuilds_the_model_from_the_checkpoint_alone(self, tmp_path: Path) -> None:
        torch.manual_seed(0)
        model = Transformer(TINY).eval()
        payload = {"model_config": dataclasses.asdict(TINY), "model": model.state_dict()}
        loaded = load_model(save_checkpoint(tmp_path / "ckpt.pt", payload))

        assert not loaded.training
        assert loaded.config == model.config
        tokens = torch.randint(0, TINY.vocab_size, (2, 8))
        with torch.no_grad():
            torch.testing.assert_close(loaded(tokens), model(tokens))
