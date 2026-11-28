from miniprover.data.chat import encode_sft, extract_completion, render_example, render_prompt
from miniprover.tokenizer import CharTokenizer

PROMPT = "prove: a+b = b+a"
COMPLETION = "a+b\n= b+a by add_comm\nqed"


class TestTemplate:
    def test_example_is_a_document_with_a_user_and_an_assistant_turn(self) -> None:
        assert render_example(PROMPT, COMPLETION) == (
            f"<|bos|><|user|>{PROMPT}<|assistant|>{COMPLETION}<|eos|>"
        )

    def test_prompt_ends_where_the_model_starts_writing(self) -> None:
        assert render_prompt(PROMPT).endswith("<|assistant|>")


class TestEncodeSft:
    def test_ids_spell_the_rendered_example(self, tokenizer: CharTokenizer) -> None:
        ids, _ = encode_sft(tokenizer, PROMPT, COMPLETION)
        assert tokenizer.decode(ids) == render_example(PROMPT, COMPLETION)

    def test_mask_selects_the_completion_and_eos(self, tokenizer: CharTokenizer) -> None:
        ids, mask = encode_sft(tokenizer, PROMPT, COMPLETION)
        assert len(mask) == len(ids)
        trained = [i for i, m in zip(ids, mask, strict=True) if m]
        ignored = [i for i, m in zip(ids, mask, strict=True) if not m]
        assert tokenizer.decode(trained) == f"{COMPLETION}<|eos|>"
        assert tokenizer.decode(ignored) == render_prompt(PROMPT)


class TestExtractCompletion:
    def test_cuts_at_the_first_eos(self) -> None:
        assert extract_completion(f"{COMPLETION}<|eos|>junk<|eos|>") == COMPLETION

    def test_keeps_a_truncated_generation_whole(self) -> None:
        assert extract_completion("a+b\n= b+a by") == "a+b\n= b+a by"
