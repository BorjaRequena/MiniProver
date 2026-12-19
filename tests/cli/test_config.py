import json
from pathlib import Path

import pytest
from omegaconf.errors import ConfigKeyError, MissingMandatoryValue, ValidationError

from miniprover.cli.config import load_train_config, to_yaml
from miniprover.tokenizer import CharTokenizer

CONFIGS = Path(__file__).parents[2] / "configs"

MINIMAL = """
data: {train_shard: shards/train.npy}
run: {out_dir: runs/test}
"""


def write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


class TestLoadTrainConfig:
    def test_fills_defaults_and_the_tokenizer_vocab_size(self, tmp_path: Path) -> None:
        config = load_train_config(write(tmp_path / "c.yaml", MINIMAL))
        assert config.model.vocab_size == CharTokenizer().vocab_size
        assert config.data.train_shard == "shards/train.npy"
        assert config.schedule.total_steps == 1500

    def test_overrides_win_over_the_file(self, tmp_path: Path) -> None:
        path = write(tmp_path / "c.yaml", MINIMAL + "schedule: {max_lr: 1.0e-3}\n")
        config = load_train_config(path, ["schedule.max_lr=5e-4", "seed=3"])
        assert config.schedule.max_lr == 5e-4
        assert config.seed == 3

    def test_init_from_defaults_to_none_and_loads_from_the_file(self, tmp_path: Path) -> None:
        assert load_train_config(write(tmp_path / "c.yaml", MINIMAL)).init_from is None
        path = write(tmp_path / "d.yaml", MINIMAL + "init_from: runs/pretrain_v1/ckpt_001200.pt\n")
        assert load_train_config(path).init_from == "runs/pretrain_v1/ckpt_001200.pt"

    def test_a_file_overrides_what_it_imports(self, tmp_path: Path) -> None:
        write(tmp_path / "base.yaml", MINIMAL + "seed: 1\nschedule: {max_lr: 1.0e-3}\n")
        child = write(tmp_path / "child.yaml", "import: [base.yaml]\nseed: 2\n")
        config = load_train_config(child)
        assert config.seed == 2
        assert config.schedule.max_lr == 1e-3

    def test_rejects_an_import_cycle(self, tmp_path: Path) -> None:
        write(tmp_path / "a.yaml", "import: [b.yaml]\n")
        write(tmp_path / "b.yaml", "import: [a.yaml]\n")
        with pytest.raises(ValueError, match="import cycle"):
            load_train_config(tmp_path / "a.yaml")

    def test_rejects_a_misspelled_key(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigKeyError, match="max_lr"):
            load_train_config(write(tmp_path / "c.yaml", MINIMAL), ["schedule.max_l=1e-3"])

    def test_rejects_a_value_of_the_wrong_type(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError):
            load_train_config(write(tmp_path / "c.yaml", MINIMAL), ["data.batch_size=lots"])

    def test_rejects_a_value_outside_a_literal(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="bfloat16"):
            load_train_config(write(tmp_path / "c.yaml", MINIMAL), ["precision=fp8"])

    def test_runs_the_dataclass_validation(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="total_steps"):
            load_train_config(write(tmp_path / "c.yaml", MINIMAL), ["schedule.total_steps=10"])

    def test_requires_the_fields_without_defaults(self, tmp_path: Path) -> None:
        text = "data: {train_shard: x.npy}\nrun: {device: cpu}\n"
        with pytest.raises(MissingMandatoryValue, match="out_dir"):
            load_train_config(write(tmp_path / "c.yaml", text))

    def test_a_saved_config_json_reloads_to_the_same_config(self, tmp_path: Path) -> None:
        config = load_train_config(write(tmp_path / "c.yaml", MINIMAL), ["seed=7"])
        saved = write(tmp_path / "config.json", json.dumps(config.to_dict()))
        assert load_train_config(saved) == config

    def test_the_printed_yaml_reloads_to_the_same_config(self, tmp_path: Path) -> None:
        config = load_train_config(write(tmp_path / "c.yaml", MINIMAL), ["precision=float32"])
        assert load_train_config(write(tmp_path / "printed.yaml", to_yaml(config))) == config

    @pytest.mark.parametrize(
        "path", sorted(CONFIGS.rglob("*.yaml")), ids=lambda p: str(p.relative_to(CONFIGS))
    )
    def test_every_config_in_the_repo_loads(self, path: Path) -> None:
        load_train_config(path)
