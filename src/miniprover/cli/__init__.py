"""The command line interface: the edge between the shell and the library.

    miniprover build-data ...      commands/build_data.py  ->  data.build.build_shard
    miniprover train --config ...  commands/train.py       ->  training.trainer.train

A command turns shell input into typed library objects, hands them to the
library, and turns the library's user-facing errors into messages and exit
codes. It holds no logic of its own. What the commands share:

    config.py      config files and dotted overrides -> TrainConfig
    parsing.py     argument types, e.g. '40M' -> 40_000_000
    provenance.py  a record of each launch in the run directory
    errors.py      expected errors -> a message and exit code 1

Dependencies point inward: this package imports the library, and the library
never imports this package.
"""

from .app import app, main

__all__ = ["app", "main"]
