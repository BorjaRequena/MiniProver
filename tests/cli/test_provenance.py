import json
from pathlib import Path

from miniprover.cli.provenance import record_invocation


def test_appends_one_record_per_launch(tmp_path: Path) -> None:
    record_invocation(tmp_path / "run")
    record_invocation(tmp_path / "run")
    lines = (tmp_path / "run" / "invocations.jsonl").read_text().splitlines()
    assert len(lines) == 2
    assert {"time", "argv", "git_commit", "git_dirty"} <= json.loads(lines[0]).keys()


def test_records_the_commit_of_this_repository(tmp_path: Path) -> None:
    record_invocation(tmp_path)
    record = json.loads((tmp_path / "invocations.jsonl").read_text())
    assert isinstance(record["git_commit"], str)
    assert len(record["git_commit"]) == 40
