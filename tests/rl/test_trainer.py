"""End-to-end smoke tests for the RL trainer across GRPO, DAPO, and CISPO configs."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch

from miniprover.analysis import load_run
from miniprover.model import ModelConfig, Transformer
from miniprover.rl.config import GRPOAlgoConfig, RLConfig, RLEvalConfig, RLRunConfig, RolloutConfig
from miniprover.rl.trainer import train_rl
from miniprover.tokenizer import CharTokenizer
from miniprover.training.checkpoint import load_model, save_checkpoint


def _write_tiny_sft_ckpt(tmp_path: Path) -> Path:
    torch.manual_seed(0)
    tok = CharTokenizer()
    cfg = ModelConfig(
        vocab_size=tok.vocab_size, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2, max_seq_len=256
    )
    model = Transformer(cfg)
    ckpt = tmp_path / "sft_ckpt.pt"
    save_checkpoint(
        ckpt,
        {"step": 1, "model": model.state_dict(), "model_config": dataclasses.asdict(cfg)},
    )
    return ckpt


@pytest.mark.parametrize(
    ("name", "algo", "dynamic"),
    [
        (
            "grpo",
            GRPOAlgoConfig(
                normalize_std=True,
                clip_low=0.2,
                clip_high=0.2,
                loss_type="sequence",
                kl_coef=0.04,
                use_cispo=False,
                ppo_epochs=2,
                mini_batch_size=4,
            ),
            False,
        ),
        (
            "dapo",
            GRPOAlgoConfig(
                normalize_std=False,
                clip_low=0.2,
                clip_high=0.28,
                loss_type="token",
                kl_coef=0.0,
                use_cispo=False,
                ppo_epochs=2,
                mini_batch_size=4,
            ),
            True,
        ),
        (
            "cispo",
            GRPOAlgoConfig(
                normalize_std=False,
                clip_low=0.2,
                clip_high=0.28,
                loss_type="token",
                kl_coef=0.0,
                use_cispo=True,
                ppo_epochs=2,
                mini_batch_size=4,
            ),
            False,
        ),
    ],
)
def test_train_rl_runs_logs_and_saves_eval_compatible_checkpoint(
    tmp_path: Path, name: str, algo: GRPOAlgoConfig, dynamic: bool
) -> None:
    init_ckpt = _write_tiny_sft_ckpt(tmp_path)
    out_dir = tmp_path / f"run_{name}"
    cfg = RLConfig(
        init_from=str(init_ckpt),
        task_max_steps=2,
        total_steps=2,
        lr=1e-4,
        min_lr=1e-5,
        warmup_steps=1,
        precision="float32",
        seed=0,
        rollout=RolloutConfig(
            prompts_per_step=2,
            group_size=2,
            max_new_tokens=16,
            temperature=0.8,
            gen_batch_size=4,
            dynamic_sampling=dynamic,
            max_oversample_rounds=2,
        ),
        algo=algo,
        eval=RLEvalConfig(every=2, n_problems=4, n_samples=2, max_new_tokens=16, batch_size=4),
        run=RLRunConfig(out_dir=str(out_dir), log_every=1, checkpoint_every=2, device="cpu"),
    )

    final_ckpt = train_rl(cfg)
    assert final_ckpt.is_file()
    # Saved checkpoint must load cleanly via the shared eval loader.
    loaded = load_model(final_ckpt, device="cpu")
    assert loaded.config.d_model == 32

    # Logs must load cleanly via analysis.load_run.
    run = load_run(out_dir)
    assert list(run.metrics["step"]) == [0, 1, 2]
    assert "reward_mean" in run.metrics.columns
    assert "entropy" in run.metrics.columns
    assert "val_pass_at_1" in run.metrics.columns
    assert "tokens" in run.metrics.columns


def test_config_boundary_validates_hyperparameters() -> None:
    with pytest.raises(ValueError, match="clip_low"):
        GRPOAlgoConfig(clip_low=1.5)
    with pytest.raises(ValueError, match="clip_low"):
        GRPOAlgoConfig(clip_high=-0.1)
    with pytest.raises(ValueError, match="kl_coef"):
        GRPOAlgoConfig(kl_coef=-0.1)
    with pytest.raises(ValueError, match="advantage_eps"):
        GRPOAlgoConfig(advantage_eps=0.0)
    with pytest.raises(ValueError, match="temperature"):
        RolloutConfig(temperature=0.0)
