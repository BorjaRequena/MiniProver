"""Train from a config file, with optional dotted overrides.

python scripts/train.py --config configs/pretrain/base.yaml
python scripts/train.py --config configs/pretrain/base.yaml schedule.max_lr=1e-3 run.out_dir=runs/lr1e-3
python scripts/train.py --config configs/pretrain/smoke.yaml --print-config
python scripts/train.py --config runs/pretrain_v1/config.json   # rerun, or resume, a run

Re-running with the same run.out_dir resumes from its latest checkpoint.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from omegaconf.errors import OmegaConfBaseException

from miniprover.cli import load_train_config, record_invocation, to_yaml
from miniprover.training.trainer import train


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True, help="YAML or JSON config file")
    parser.add_argument("overrides", nargs="*", help="dotted overrides, e.g. schedule.max_lr=1e-3")
    parser.add_argument(
        "--print-config", action="store_true", help="print the resolved config and exit"
    )
    args = parser.parse_args()

    try:
        config = load_train_config(args.config, args.overrides)
    except (OmegaConfBaseException, ValueError) as e:
        sys.exit(f"invalid config: {e}")
    if args.print_config:
        print(to_yaml(config), end="")
        return
    for shard in (config.data.train_shard, config.data.val_shard):
        if shard is not None and not Path(shard).exists():
            sys.exit(f"{shard} not found: build it first with scripts/build_data.py")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    record_invocation(config.run.out_dir)
    print(f"final checkpoint: {train(config)}")


if __name__ == "__main__":
    main()
