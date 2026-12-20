"""Training config: each section validates itself on construction, and the
schedule section answers lr(step) with the WSD schedule it describes."""

from collections.abc import Callable

import pytest

from miniprover.model import ModelConfig
from miniprover.training.config import (
    DataConfig,
    MixShard,
    RunConfig,
    ScheduleConfig,
    TrainConfig,
    ValShard,
    normalize_config_dict,
)
from miniprover.training.schedule import wsd_lr

MODEL = ModelConfig(vocab_size=50, max_seq_len=128)


class TestScheduleConfig:
    def test_lr_is_the_wsd_schedule_it_describes(self) -> None:
        schedule = ScheduleConfig(total_steps=100, warmup_steps=10, decay_steps=20)
        for step in range(schedule.total_steps):
            assert schedule.lr(step) == wsd_lr(
                step,
                max_lr=schedule.max_lr,
                min_lr=schedule.min_lr,
                total_steps=schedule.total_steps,
                warmup_steps=schedule.warmup_steps,
                decay_steps=schedule.decay_steps,
            )

    def test_rejects_warmup_and_decay_longer_than_the_run(self) -> None:
        total_steps = 10
        with pytest.raises(ValueError, match="total_steps"):
            ScheduleConfig(total_steps=total_steps, warmup_steps=total_steps, decay_steps=1)


class TestTrainConfig:
    def test_init_from_is_optional_and_outside_run(self) -> None:
        config = TrainConfig(
            model=MODEL,
            data=DataConfig(mixture=[MixShard("train.npy")], seq_len=32),
            run=RunConfig(out_dir="runs/test"),
            init_from="runs/pretrain_v1/ckpt_001200.pt",
        )
        assert config.init_from == "runs/pretrain_v1/ckpt_001200.pt"
        assert config.load_optimizer is True
        assert not hasattr(config.run, "init_from")
        assert not hasattr(config.run, "load_optimizer")

    def test_rejects_a_window_longer_than_the_model_context(self) -> None:
        with pytest.raises(ValueError, match="seq_len"):
            TrainConfig(
                model=MODEL,
                data=DataConfig(mixture=[MixShard("train.npy")], seq_len=MODEL.max_seq_len + 1),
                run=RunConfig(out_dir="runs/test"),
            )

    @pytest.mark.parametrize(
        ("make", "name"),
        [
            pytest.param(
                lambda: DataConfig(mixture=[MixShard("train.npy")], batch_size=0), "batch_size"
            ),
            pytest.param(lambda: RunConfig(out_dir="runs/test", log_every=0), "log_every"),
            pytest.param(
                lambda: ScheduleConfig(total_steps=0, warmup_steps=0, decay_steps=0), "total_steps"
            ),
        ],
    )
    def test_rejects_non_positive_sizes(self, make: Callable[[], object], name: str) -> None:
        with pytest.raises(ValueError, match=name):
            make()


class TestMixtureConfig:
    def test_rejects_an_empty_mixture(self) -> None:
        with pytest.raises(ValueError, match="mixture"):
            DataConfig(mixture=[])

    def test_rejects_a_non_positive_weight(self) -> None:
        with pytest.raises(ValueError, match="weight"):
            MixShard("train.npy", weight=0)

    def test_rejects_duplicate_val_shard_names(self) -> None:
        with pytest.raises(ValueError, match="unique"):
            DataConfig(
                mixture=[MixShard("train.npy")],
                val_shards=[ValShard("val", "a.npy"), ValShard("val", "b.npy")],
            )

    def test_legacy_train_and_val_shards_become_a_one_shard_mixture(self) -> None:
        normalized = normalize_config_dict(
            {"data": {"train_shard": "train.npy", "val_shard": "val.npy", "batch_size": 8}}
        )
        assert normalized["data"] == {
            "mixture": [{"shard": "train.npy", "weight": 1.0}],
            "val_shards": [{"name": "val", "shard": "val.npy"}],
            "batch_size": 8,
        }

    def test_legacy_null_val_shard_becomes_no_val_shards(self) -> None:
        normalized = normalize_config_dict(
            {"data": {"train_shard": "train.npy", "val_shard": None}}
        )
        assert normalized["data"]["val_shards"] == []

    def test_from_dict_round_trips_and_fills_defaults_for_legacy_configs(self) -> None:
        cfg = TrainConfig(
            model=MODEL,
            data=DataConfig(
                mixture=[MixShard("train.npy", 0.8), MixShard("replay.npy", 0.2)],
                val_shards=[ValShard("val", "val.npy")],
                seq_len=32,
            ),
            run=RunConfig(out_dir="runs/test"),
            init_from="runs/parent/ckpt_000100.pt",
            load_optimizer=False,
        )
        assert TrainConfig.from_dict(cfg.to_dict()) == cfg

        # legacy dict: old train_shard/val_shard keys, missing init_from and load_optimizer
        legacy = {
            "model": cfg.to_dict()["model"],
            "data": {"train_shard": "train.npy", "val_shard": "val.npy", "seq_len": 32},
            "run": {"out_dir": "runs/legacy"},
        }
        rebuilt = TrainConfig.from_dict(legacy)
        assert rebuilt.data.mixture == [MixShard("train.npy", 1.0)]
        assert rebuilt.data.val_shards == [ValShard("val", "val.npy")]
        assert rebuilt.init_from is None
        assert rebuilt.load_optimizer is True
