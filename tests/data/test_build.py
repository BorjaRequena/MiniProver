import json
from pathlib import Path

import numpy as np
import pytest

from miniprover.data.build import build_shard, generate_tokens, load_shard
from miniprover.tasks.rewrite.task import RewriteTask
from miniprover.tokenizer import CharTokenizer


class TestGenerateTokens:
    def test_produces_at_least_the_requested_tokens(self, task: RewriteTask) -> None:
        assert len(generate_tokens(task, "midtrain", 1_000, seed="s")) >= 1_000

    def test_documents_are_framed_by_bos_and_eos(
        self, task: RewriteTask, tokenizer: CharTokenizer
    ) -> None:
        tokens = generate_tokens(task, "midtrain", 1_000, seed="s")
        documents = tokenizer.decode(tokens.tolist()).split("<|eos|>")
        assert documents.pop() == ""
        assert all(doc.startswith("<|bos|>prove: ") for doc in documents)

    def test_same_seed_gives_same_tokens(self, task: RewriteTask) -> None:
        a = generate_tokens(task, "pretrain", 1_000, seed="s")
        b = generate_tokens(task, "pretrain", 1_000, seed="s")
        assert np.array_equal(a, b)


class TestBuildShard:
    def test_writes_uint8_tokens_and_a_metadata_sidecar(
        self, task: RewriteTask, tokenizer: CharTokenizer, tmp_path: Path
    ) -> None:
        path = build_shard(task, "midtrain", 2_000, tmp_path / "midtrain", seed=3)
        tokens = load_shard(path)
        metadata = json.loads((tmp_path / "midtrain.json").read_text())
        assert path == tmp_path / "midtrain.npy"
        assert tokens.dtype == np.uint8
        assert metadata["n_tokens"] == len(tokens)
        assert metadata["vocab"] == [tokenizer.decode([i]) for i in range(tokenizer.vocab_size)]
        assert (metadata["task"], metadata["kind"], metadata["seed"]) == ("rewrite", "midtrain", 3)

    def test_holds_whole_documents(
        self, task: RewriteTask, tokenizer: CharTokenizer, tmp_path: Path
    ) -> None:
        path = build_shard(task, "midtrain", 2_000, tmp_path / "midtrain", chunk_tokens=700)
        tokens = load_shard(path)
        assert len(tokens) >= 2_000
        assert tokens[0] == tokenizer.bos_id
        assert tokens[-1] == tokenizer.eos_id

    @pytest.mark.parametrize("name", ["midtrain.npy", "midtrain.v1"])
    def test_rejects_an_output_name_with_an_extension(
        self, task: RewriteTask, tmp_path: Path, name: str
    ) -> None:
        # out_path names both files (.npy and .json), so it must not carry a suffix
        with pytest.raises(ValueError, match="without an extension"):
            build_shard(task, "midtrain", 1_000, tmp_path / name)
        assert not any(tmp_path.iterdir())

    def test_output_does_not_depend_on_the_number_of_workers(
        self, task: RewriteTask, tmp_path: Path
    ) -> None:
        serial = build_shard(task, "pretrain", 6_000, tmp_path / "a", chunk_tokens=2_000)
        parallel = build_shard(
            task, "pretrain", 6_000, tmp_path / "b", chunk_tokens=2_000, workers=2
        )
        assert np.array_equal(load_shard(serial), load_shard(parallel))

    def test_load_shard_memory_maps_the_file(self, task: RewriteTask, tmp_path: Path) -> None:
        path = build_shard(task, "midtrain", 1_000, tmp_path / "midtrain")
        assert isinstance(load_shard(path), np.memmap)
