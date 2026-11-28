"""Pre-generate token shards so training never waits on Python data generation.

A shard is a flat uint8 array of whole documents, each framed as BOS ... EOS,
saved as .npy with a .json sidecar recording how it was made. Training samples
random fixed-length windows from it (nanoGPT-style packing). Windows may span
document boundaries, which is standard for pre-training.
"""

from __future__ import annotations

import dataclasses
import json
import random
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ..tasks import Split, Task
from ..tokenizer import BOS, EOS, CharTokenizer
from .documents import DocumentKind, make_document

Tokens = npt.NDArray[np.uint8]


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


def build_shard(
    task: Task[Any],
    kind: DocumentKind,
    n_tokens: int,
    out_path: str | Path,
    *,
    seed: int = 0,
    split: Split = "train",
    workers: int = 1,
    chunk_tokens: int = 1_000_000,
) -> Path:
    """Generate at least `n_tokens` tokens in parallel chunks and save them as
    `<out_path>.npy` plus a `<out_path>.json` sidecar. Returns the .npy path.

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
    job = partial(generate_tokens, task, kind, split=split)
    if workers == 1:  # in-process: easier to debug and profile
        chunks = list(map(job, sizes, seeds))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            chunks = list(pool.map(job, sizes, seeds))
    tokens = np.concatenate(chunks)

    path = base.with_suffix(".npy")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, tokens)
    task_config: dict[str, Any] = (
        dataclasses.asdict(task)
        if dataclasses.is_dataclass(task) and not isinstance(task, type)
        else {}
    )
    metadata = {
        "task": task.name,
        "task_config": task_config,
        "kind": kind,
        "split": split,
        "seed": seed,
        "n_tokens": int(tokens.size),
        "dtype": "uint8",
        "vocab": tok.int_to_str,
    }
    base.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    return path


def load_shard(path: str | Path) -> Tokens:
    """Memory-map a shard: no copy into RAM, safe to share across dataloader workers."""
    tokens: Tokens = np.load(Path(path), mmap_mode="r")
    return tokens
