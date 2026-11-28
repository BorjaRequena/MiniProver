"""Chat template: how a prompt and a completion are wrapped in special tokens.

<|bos|><|user|>{prompt}<|assistant|>{completion}<|eos|>

A conversation is a document, so it is framed by BOS ... EOS like pre-training text.
"""

from __future__ import annotations

from ..tokenizer import ASSISTANT, BOS, EOS, USER, CharTokenizer


def render_prompt(prompt: str) -> str:
    """What the model is conditioned on at SFT, RL and eval time."""
    return f"{BOS}{USER}{prompt}{ASSISTANT}"


def render_example(prompt: str, completion: str) -> str:
    return f"{render_prompt(prompt)}{completion}{EOS}"


def encode_sft(
    tokenizer: CharTokenizer, prompt: str, completion: str
) -> tuple[list[int], list[int]]:
    """Token ids and a loss mask: 1 on the completion and its EOS, 0 on the prompt.

    mask[i] says whether ids[i] is trained on as a *target*. When you shift ids
    into (inputs, targets), shift the mask together with the targets.
    """
    prompt_ids = tokenizer.encode(render_prompt(prompt))
    completion_ids = tokenizer.encode(completion + EOS)
    return prompt_ids + completion_ids, [0] * len(prompt_ids) + [1] * len(completion_ids)


def extract_completion(generated: str) -> str:
    """What a task's reward should see: the model output, cut at the first EOS."""
    return generated.split(EOS, 1)[0]
