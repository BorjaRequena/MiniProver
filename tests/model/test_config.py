"""ModelConfig: derived sizes and validation."""

import pytest

from miniprover.model import ModelConfig

VOCAB = 50
N_HEADS = 4


def config(d_model: int, ffn_multiple_of: int) -> ModelConfig:
    return ModelConfig(VOCAB, d_model=d_model, n_heads=N_HEADS, ffn_multiple_of=ffn_multiple_of)


class TestFfnHiddenDim:
    @pytest.mark.parametrize(
        ("d_model", "ffn_multiple_of", "expected"),
        [
            (256, 1, 682),  # no rounding: floor(8/3 · 256)
            (256, 64, 704),
            (256, 256, 768),
            (384, 64, 1024),  # 8/3 · 384 is already a multiple
            (512, 64, 1408),
            (512, 256, 1536),
        ],
    )
    def test_rounds_eight_thirds_up_to_the_multiple(
        self, d_model: int, ffn_multiple_of: int, expected: int
    ) -> None:
        assert config(d_model, ffn_multiple_of).ffn_hidden_dim == expected

    @pytest.mark.parametrize("ffn_multiple_of", [1, 64, 256])
    @pytest.mark.parametrize("d_model", [256, 384, 512, 768])
    def test_matches_a_4x_mlp_parameter_count_within_rounding(
        self, d_model: int, ffn_multiple_of: int
    ) -> None:
        hidden = config(d_model, ffn_multiple_of).ffn_hidden_dim
        assert hidden % ffn_multiple_of == 0
        swiglu, mlp_4x = 3 * d_model * hidden, 8 * d_model**2
        assert abs(swiglu - mlp_4x) < 3 * d_model * ffn_multiple_of


class TestValidation:
    def test_rejects_d_model_not_divisible_by_n_heads(self) -> None:
        with pytest.raises(ValueError, match="divisible"):
            ModelConfig(VOCAB, d_model=100, n_heads=3)

    @pytest.mark.parametrize("n_kv_heads", [0, 3, 8])
    def test_rejects_n_heads_not_a_multiple_of_n_kv_heads(self, n_kv_heads: int) -> None:
        with pytest.raises(ValueError, match="n_kv_heads"):
            ModelConfig(VOCAB, n_heads=4, n_kv_heads=n_kv_heads)

    @pytest.mark.parametrize("n_kv_heads", [1, 2, 4])  # MQA, GQA, MHA
    def test_accepts_divisors_of_n_heads(self, n_kv_heads: int) -> None:
        assert ModelConfig(VOCAB, n_heads=4, n_kv_heads=n_kv_heads).n_kv_heads == n_kv_heads

    def test_rejects_odd_head_dim(self) -> None:
        with pytest.raises(ValueError, match="even"):
            ModelConfig(VOCAB, d_model=60, n_heads=4)  # head_dim = 15

    @pytest.mark.parametrize("ffn_multiple_of", [0, -64])
    def test_rejects_non_positive_ffn_multiple_of(self, ffn_multiple_of: int) -> None:
        with pytest.raises(ValueError, match="ffn_multiple_of"):
            config(256, ffn_multiple_of)
