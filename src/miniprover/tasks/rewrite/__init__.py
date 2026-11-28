"""Rewrite task ("mini-Lean"): prove algebraic identities by chaining rewrite rules.

    prove: (a+b)*c = (c*b)+(a*c)
    (a+b)*c
    = c*(a+b) by mul_comm
    = (c*a)+(c*b) by distrib
    = (c*b)+(c*a) by add_comm
    = (c*b)+(a*c) by mul_comm
    qed

Modules, in dependency order (each imports only the ones above it):

    expr      expressions: printing, parsing, evaluation (the semantics)
    rules     rewrite rules and the one-step rewriting engine
    proof     Theorem/Step types and the textual proof format
    verify    the proof checker (ground truth and RL reward)
    generate  random theorems via random walks; train/test split
    task      RewriteTask, implementing the Task protocol
"""

from .expr import Expr, evaluate, parse, to_str
from .proof import Step, Theorem
from .rules import RULES, Rule
from .task import RewriteTask
from .verify import Verdict, check_proof

__all__ = [
    "RULES",
    "Expr",
    "RewriteTask",
    "Rule",
    "Step",
    "Theorem",
    "Verdict",
    "check_proof",
    "evaluate",
    "parse",
    "to_str",
]
