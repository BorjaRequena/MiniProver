"""Config loading at the CLI edge: TrainConfig defaults, then the tokenizer's
vocab_size, then a YAML file after the files it imports, then dotted overrides.
Typos, wrong types, missing fields and failed dataclass checks all raise."""

import json
from pathlib import Path

import pytest
from omegaconf.errors import ConfigKeyError, MissingMandatoryValue, ValidationError

from miniprover.cli import load_train_config, parse_count, record_invocation, to_yaml
from miniprover.tokenizer import CharTokenizer
from miniprover.training.config import TrainConfig

CONFIGS = Path(__file__).parents[1] / "configs"
TRAIN_SHARD, OUT_DIR = "shards/train.npy", "runs/test"
MINIMAL = f"data: {{train_shard: {TRAIN_SHARD}}}\nrun: {{out_dir: {OUT_DIR}}}\n"


def write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def minimal_config(tmp_path: Path, overrides: list[str] | None = None) -> TrainConfig:
    return load_train_config(write(tmp_path / "minimal.yaml", MINIMAL), overrides or [])


class TestParseCount:
    @pytest.mark.parametrize(
        ("text", "count"),
        [("200M", 200 * 10**6), ("1.5k", int(1.5 * 10**3)), ("2G", 2 * 10**9), ("42", 42)],
    )
    def test_parses_suffixes(self, text: str, count: int) -> None:
        assert parse_count(text) == count


class TestLoadTrainConfig:
    def test_fills_defaults_and_the_tokenizer_vocab_size(self, tmp_path: Path) -> None:
        config = minimal_config(tmp_path)
        defaults = TrainConfig(model=config.model, data=config.data, run=config.run)
        assert config.model.vocab_size == CharTokenizer().vocab_size
        assert config.data.train_shard == TRAIN_SHARD
        assert config.run.out_dir == OUT_DIR
        assert config == defaults

    def test_overrides_win_over_the_file(self, tmp_path: Path) -> None:
        file_lr, override_lr = 1e-3, 5e-4
        path = write(tmp_path / "c.yaml", MINIMAL + f"schedule: {{max_lr: {file_lr}}}\n")
        config = load_train_config(path, [f"schedule.max_lr={override_lr}"])
        assert config.schedule.max_lr == override_lr

    def test_a_file_overrides_what_it_imports(self, tmp_path: Path) -> None:
        base_seed, child_seed, base_lr = 1, 2, 1e-3
        write(
            tmp_path / "base.yaml",
            MINIMAL + f"seed: {base_seed}\nschedule: {{max_lr: {base_lr}}}\n",
        )
        child = write(tmp_path / "child.yaml", f"import: [base.yaml]\nseed: {child_seed}\n")
        config = load_train_config(child)
        assert config.seed == child_seed
        assert config.schedule.max_lr == base_lr

    def test_rejects_an_import_cycle(self, tmp_path: Path) -> None:
        write(tmp_path / "a.yaml", "import: [b.yaml]\n")
        write(tmp_path / "b.yaml", "import: [a.yaml]\n")
        with pytest.raises(ValueError, match="import cycle"):
            load_train_config(tmp_path / "a.yaml")

    def test_rejects_a_misspelled_key_and_suggests_the_right_one(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigKeyError, match="max_lr"):
            minimal_config(tmp_path, ["schedule.max_l=1e-3"])

    def test_rejects_a_value_of_the_wrong_type(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError):
            minimal_config(tmp_path, ["data.batch_size=lots"])

    def test_rejects_a_value_outside_a_literal(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="bfloat16"):
            minimal_config(tmp_path, ["precision=fp8"])

    def test_runs_the_dataclass_validation(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="total_steps"):
            minimal_config(tmp_path, ["schedule.total_steps=1", "schedule.warmup_steps=2"])

    def test_requires_the_fields_without_defaults(self, tmp_path: Path) -> None:
        no_out_dir = f"data: {{train_shard: {TRAIN_SHARD}}}\nrun: {{device: cpu}}\n"
        with pytest.raises(MissingMandatoryValue, match="out_dir"):
            load_train_config(write(tmp_path / "c.yaml", no_out_dir))

    def test_a_saved_config_json_reloads_to_the_same_config(self, tmp_path: Path) -> None:
        config = minimal_config(tmp_path, ["seed=7"])
        saved = write(tmp_path / "config.json", json.dumps(config.to_dict()))
        assert load_train_config(saved) == config

    def test_the_printed_yaml_reloads_to_the_same_config(self, tmp_path: Path) -> None:
        config = minimal_config(tmp_path, ["precision=float32"])
        assert load_train_config(write(tmp_path / "printed.yaml", to_yaml(config))) == config

    @pytest.mark.parametrize(
        "path", sorted(CONFIGS.rglob("*.yaml")), ids=lambda p: str(p.relative_to(CONFIGS))
    )
    def test_every_config_in_the_repo_loads(self, path: Path) -> None:
        load_train_config(path)


class TestRecordInvocation:
    def test_appends_one_line_per_launch(self, tmp_path: Path) -> None:
        n_launches = 2
        for _ in range(n_launches):
            record_invocation(tmp_path)
        lines = (tmp_path / "invocations.jsonl").read_text().splitlines()
        assert len(lines) == n_launches
        for line in lines:
            assert json.loads(line).keys() == {"time", "argv", "git_commit", "git_dirty"}
