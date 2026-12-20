"""Pre-generate token shards so training never waits on Python data generation.

A shard is a flat uint8 array of whole documents, each framed as BOS ... EOS,
saved as `<out>.npy` with a `<out>.json` sidecar recording how it was made.
SFT shards also write `<out>_mask.npy` (uint8 0/1) aligned with the tokens.
Training samples random fixed-length windows from it (nanoGPT-style packing).
"""

from __future__ import annotations

import dataclasses
import json
import random
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from ..tasks import Split, Task
from ..tokenizer import BOS, EOS, CharTokenizer
from .chat import encode_sft
from .documents import DocumentKind, make_document, sft_pair

Tokens = npt.NDArray[np.uint8]
ShardKind = Literal["pretrain", "midtrain", "sft"]


def mask_path(shard_path: str | Path) -> Path:
    """Companion loss-mask file for an SFT shard: `<name>.npy` -> `<name>_mask.npy`."""
    path = Path(shard_path)
    return path.with_name(f"{path.stem}_mask.npy")


def generate_tokens(
    task: Task[Any], kind: DocumentKind, n_tokens: int, seed: str, split: Split = "train"
) -> Tokens:
    """At least `n_tokens` tokens of whole documents, each framed as BOS ... EOS."""
    tok = CharTokenizer()
    rng = random.Random(seed)
    ids: list[int] = []
    while len(ids) < n_tokens:
        ids.extend(tok.encode(BOS + make_document(task, kind, rng, split) + EOS))
    return np.array(ids, dtype=np.uint8)


def generate_sft_tokens(
    task: Task[Any], n_tokens: int, seed: str, split: Split = "train"
) -> tuple[Tokens, Tokens]:
    """At least `n_tokens` tokens of whole chat-formatted SFT examples and their 0/1 loss mask."""
    tok = CharTokenizer()
    rng = random.Random(seed)
    ids: list[int] = []
    mask: list[int] = []
    while len(ids) < n_tokens:
        prompt, completion = sft_pair(task, rng, split)
        example_ids, example_mask = encode_sft(tok, prompt, completion)
        ids.extend(example_ids)
        mask.extend(example_mask)
    return np.array(ids, dtype=np.uint8), np.array(mask, dtype=np.uint8)


def _run_chunks[T](
    job: Callable[[int, str], T],
    sizes: Sequence[int],
    seeds: Sequence[str],
    workers: int,
) -> list[T]:
    if workers == 1:  # in-process: easier to debug and profile
        return list(map(job, sizes, seeds))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(job, sizes, seeds))


def build_shard(
    task: Task[Any],
    kind: ShardKind,
    n_tokens: int,
    out_path: str | Path,
    *,
    seed: int = 0,
    split: Split = "train",
    workers: int = 1,
    chunk_tokens: int = 1_000_000,
) -> Path:
    """Generate at least `n_tokens` tokens in parallel chunks and save them as
    `<out_path>.npy` plus a `<out_path>.json` sidecar (and `<out_path>_mask.npy`
    for `sft`). Returns the .npy path.

    Chunk i is seeded from (kind, split, seed, i) only, so the output is
    identical for any number of workers. Chunks hold whole documents, so the
    shard overshoots `n_tokens` by less than one document per chunk.
    """
    base = Path(out_path)
    if base.suffix:
        raise ValueError(
            f"out_path must be a name without an extension (e.g. midtrain_v1), got {base.name!r}"
        )
    tok = CharTokenizer()
    if tok.vocab_size > np.iinfo(np.uint8).max + 1:  # 255 + 1
        raise ValueError("vocabulary does not fit in uint8")

    n_chunks = -(-n_tokens // chunk_tokens)  # ceiling division
    sizes = [min(chunk_tokens, n_tokens - i * chunk_tokens) for i in range(n_chunks)]
    seeds = [f"{kind}-{split}-{seed}-{i}" for i in range(n_chunks)]

    path = base.with_suffix(".npy")
    path.parent.mkdir(parents=True, exist_ok=True)
    mask_file: Path | None = None

    if kind == "sft":
        sft_chunks = _run_chunks(
            partial(generate_sft_tokens, task, split=split), sizes, seeds, workers
        )
        tokens = np.concatenate([chunk_ids for chunk_ids, _ in sft_chunks])
        loss_mask = np.concatenate([chunk_mask for _, chunk_mask in sft_chunks])
        mask_file = mask_path(path)
        np.save(mask_file, loss_mask)
    else:
        chunks = _run_chunks(
            partial(generate_tokens, task, kind, split=split), sizes, seeds, workers
        )
        tokens = np.concatenate(chunks)

    np.save(path, tokens)
    task_config: dict[str, Any] = (
        dataclasses.asdict(task)
        if dataclasses.is_dataclass(task) and not isinstance(task, type)
        else {}
    )
    metadata: dict[str, Any] = {
        "task": task.name,
        "task_config": task_config,
        "kind": kind,
        "split": split,
        "seed": seed,
        "n_tokens": int(tokens.size),
        "dtype": "uint8",
        "vocab": tok.int_to_str,
    }
    if mask_file is not None:
        metadata["mask"] = mask_file.name
    base.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    return path


def load_shard(path: str | Path) -> Tokens:
    """Memory-map a shard: no copy into RAM, safe to share across dataloader workers."""
    tokens: Tokens = np.load(Path(path), mmap_mode="r")
    return tokens


def load_mask(shard_path: str | Path) -> Tokens | None:
    """Memory-map the companion loss mask for `shard_path`, or None if it has none."""
    path = mask_path(shard_path)
    if not path.exists():
        return None
    mask: Tokens = np.load(path, mmap_mode="r")
    return mask
