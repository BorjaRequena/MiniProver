"""KV cache: the buffer on its own, then the headline property: decoding with
the cache (prefill + one token at a time, or in chunks) matches the full forward."""

import pytest
import torch
from torch import Tensor

from miniprover.model.layers import CausalSelfAttention, KVCache, RoPE

BATCH, SEQ, D_MODEL, N_HEADS = 2, 7, 32, 4
D_HEAD = D_MODEL // N_HEADS
MAX_SEQ_LEN = 16
SEED = 0


def generator() -> torch.Generator:
    return torch.Generator().manual_seed(SEED)


def new_cache(n_kv_heads: int, max_seq_len: int = MAX_SEQ_LEN) -> KVCache:
    return KVCache(
        BATCH, n_kv_heads, max_seq_len, D_HEAD, dtype=torch.float32, device=torch.device("cpu")
    )


def kv(n_kv_heads: int, seq: int) -> tuple[Tensor, Tensor]:
    k, v = torch.randn(2, BATCH, n_kv_heads, seq, D_HEAD, generator=generator())
    return k, v


@pytest.fixture(params=[1, 2, N_HEADS], ids=["mqa", "gqa", "mha"])
def n_kv_heads(request: pytest.FixtureRequest) -> int:
    return request.param


@pytest.fixture
def attn(n_kv_heads: int) -> CausalSelfAttention:
    torch.manual_seed(SEED)
    return CausalSelfAttention(D_MODEL, N_HEADS, RoPE(), n_kv_heads=n_kv_heads)


@pytest.fixture
def x() -> Tensor:
    return torch.randn(BATCH, SEQ, D_MODEL, generator=generator())


class TestKVCache:
    def test_starts_empty(self, n_kv_heads: int) -> None:
        assert new_cache(n_kv_heads).length == 0

    def test_update_returns_everything_written_so_far(self, n_kv_heads: int) -> None:
        cache = new_cache(n_kv_heads)
        k1, v1 = kv(n_kv_heads, 3)
        k2, v2 = kv(n_kv_heads, 2)
        cache.update(k1, v1)
        k, v = cache.update(k2, v2)
        assert cache.length == 5
        torch.testing.assert_close(k, torch.cat([k1, k2], dim=2))
        torch.testing.assert_close(v, torch.cat([v1, v2], dim=2))

    def test_writing_past_max_seq_len_raises(self, n_kv_heads: int) -> None:
        cache = new_cache(n_kv_heads, max_seq_len=4)
        cache.update(*kv(n_kv_heads, 3))
        with pytest.raises(ValueError, match="Cache overflow"):
            cache.update(*kv(n_kv_heads, 2))


class TestCachedAttention:
    @pytest.mark.parametrize(
        "chunks",
        [
            [SEQ],  # prefill only
            [3, 1, 1, 1, 1],  # prefill, then decode one token at a time
            [1] * SEQ,  # decode from an empty cache
            [3, 2, 2],  # chunked prefill: several new tokens on top of a non-empty cache
        ],
        ids=["prefill", "prefill+decode", "decode-only", "chunked"],
    )
    def test_matches_the_full_forward_pass(
        self, attn: CausalSelfAttention, x: Tensor, n_kv_heads: int, chunks: list[int]
    ) -> None:
        cache = new_cache(n_kv_heads)
        outputs, start = [], 0
        for size in chunks:
            outputs.append(attn(x[:, start : start + size], kv_cache=cache))
            start += size
        assert cache.length == SEQ
        torch.testing.assert_close(torch.cat(outputs, dim=1), attn(x))

    @pytest.mark.parametrize(
        "device",
        [
            "cpu",
            pytest.param(
                "mps",
                marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS"),
            ),
        ],
    )
    def test_runs_on_the_device_of_its_inputs(
        self, attn: CausalSelfAttention, x: Tensor, n_kv_heads: int, device: str
    ) -> None:
        # tensors created inside forward (positions, masks) must follow x's device
        attn, x = attn.to(device), x.to(device)
        cache = KVCache(BATCH, n_kv_heads, MAX_SEQ_LEN, D_HEAD, device=torch.device(device))
        prefill, decode = attn(x[:, :3], kv_cache=cache), attn(x[:, 3:4], kv_cache=cache)
        assert prefill.device.type == decode.device.type == device
