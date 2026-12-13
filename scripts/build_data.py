"""Build token shards for pre-training and mid-training.

python scripts/build_data.py --kind pretrain --tokens 200M --out shards/pretrain --workers 8
python scripts/build_data.py --kind midtrain --tokens 50M --out shards/midtrain --workers 8
python scripts/build_data.py --kind midtrain --tokens 1M --split test --out shards/midtrain_val
"""

from __future__ import annotations

import argparse

from miniprover.cli import parse_count
from miniprover.data.build import build_shard, load_shard
from miniprover.tasks.rewrite import RewriteTask


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--kind", choices=["pretrain", "midtrain"], required=True)
    parser.add_argument("--tokens", type=parse_count, required=True)
    parser.add_argument(
        "--out", required=True, help="output name without extension; writes <out>.npy and .json"
    )
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=6, help="task difficulty")
    args = parser.parse_args()

    task = RewriteTask(max_steps=args.max_steps)
    path = build_shard(
        task,
        args.kind,
        args.tokens,
        args.out,
        seed=args.seed,
        split=args.split,
        workers=args.workers,
    )
    print(f"wrote {len(load_shard(path)):,} tokens to {path}")


if __name__ == "__main__":
    main()
