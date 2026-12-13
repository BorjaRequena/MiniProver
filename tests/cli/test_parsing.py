import pytest

from miniprover.cli.parsing import parse_count


@pytest.mark.parametrize(
    ("text", "count"),
    [("200M", 200_000_000), ("1.5k", 1_500), ("2G", 2 * 10**9), ("42", 42), (" 3M ", 3 * 10**6)],
)
def test_parse_count_reads_unit_suffixes(text: str, count: int) -> None:
    assert parse_count(text) == count


def test_parse_count_rejects_text_that_is_not_a_count() -> None:
    with pytest.raises(ValueError, match="lots"):
        parse_count("lots")
