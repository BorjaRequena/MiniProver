import pytest

from miniprover.tokenizer import BOS, EOS, CharTokenizer


class TestEncodeDecode:
    def test_round_trips_text(self, tokenizer: CharTokenizer) -> None:
        text = "prove: a*(b+0) = a*b\n= a*b by add_zero"
        assert tokenizer.decode(tokenizer.encode(text)) == text

    def test_one_id_per_character(self, tokenizer: CharTokenizer) -> None:
        assert len(tokenizer.encode("a+b")) == 3

    def test_special_tokens_are_single_ids(self, tokenizer: CharTokenizer) -> None:
        assert tokenizer.encode(f"{BOS}a{EOS}") == [
            tokenizer.bos_id,
            *tokenizer.encode("a"),
            tokenizer.eos_id,
        ]

    def test_rejects_characters_outside_the_vocabulary(self, tokenizer: CharTokenizer) -> None:
        with pytest.raises(ValueError, match="'X'"):
            tokenizer.encode("X")


class TestVocabulary:
    def test_fits_in_uint8(self, tokenizer: CharTokenizer) -> None:
        assert tokenizer.vocab_size <= 256

    def test_special_ids_are_distinct(self, tokenizer: CharTokenizer) -> None:
        assert len({tokenizer.pad_id, tokenizer.bos_id, tokenizer.eos_id}) == 3

    def test_every_id_decodes_to_a_distinct_token(self, tokenizer: CharTokenizer) -> None:
        tokens = [tokenizer.decode([i]) for i in range(tokenizer.vocab_size)]
        assert len(set(tokens)) == tokenizer.vocab_size
