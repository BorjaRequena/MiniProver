"""Evaluation: unbiased pass@k, failure breakdowns, and model/task-agnostic runner.

Layered by responsibility so the core evaluator knows nothing about models,
tokenizers, or specific tasks:

    metrics.py    pure math (pass@k), aggregation, and JSON persistence
    runner.py     Completer & Verifiable protocols + generic evaluate_problems loop
    completer.py  ModelCompleter adapter over Transformer, CharTokenizer and chat.py
"""

from .completer import ModelCompleter, PromptFormat, SamplingConfig, format_prompt
from .metrics import (
    EvalSummary,
    GroupMetrics,
    Outcome,
    ProblemEval,
    pass_at_k,
    resolve_ks,
    save_eval,
    summarize,
)
from .runner import (
    Completer,
    Verifiable,
    evaluate_problems,
    make_scorer,
    sample_eval_problems,
)

__all__ = [
    "Completer",
    "EvalSummary",
    "GroupMetrics",
    "ModelCompleter",
    "Outcome",
    "ProblemEval",
    "PromptFormat",
    "SamplingConfig",
    "Verifiable",
    "evaluate_problems",
    "format_prompt",
    "make_scorer",
    "pass_at_k",
    "resolve_ks",
    "sample_eval_problems",
    "save_eval",
    "summarize",
]
