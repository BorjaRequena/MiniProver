import pytest

from miniprover.cli.parsing import parse_count, parse_ks


@pytest.mark.parametrize(
    ("text", "count"),
    [("200M", 200_000_000), ("1.5k", 1_500), ("2G", 2 * 10**9), ("42", 42), (" 3M ", 3 * 10**6)],
)
def test_parse_count_reads_unit_suffixes(text: str, count: int) -> None:
    assert parse_count(text) == count


def test_parse_count_rejects_text_that_is_not_a_count() -> None:
    with pytest.raises(ValueError, match="lots"):
        parse_count("lots")


def test_parse_ks_reads_comma_separated_integers() -> None:
    assert parse_ks("1, 4, 8,16") == (1, 4, 8, 16)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "comma-separated"),
        ("1,,4", "comma-separated"),
        ("1,", "comma-separated"),
        ("1,a", "comma-separated"),
        ("0,4", "at least 1"),
    ],
)
def test_parse_ks_rejects_invalid_lists(text: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_ks(text)
