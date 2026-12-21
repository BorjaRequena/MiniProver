# MiniProver

> A minimal Lean-inspired algebraic theorem prover built from scratch in PyTorch — covering the full modern LLM lifecycle: **pre-training → mid-training → SFT → RLVR (GRPO, DAPO, Dr. GRPO, CISPO)**.

Theorem proving is an ideal testbed for learning modern LLM architecture and post-training end to end: we can generate unlimited synthetic problems, and verify every proof deterministically.
For this little project, we have devised a simple formal language for algebraic manipulation that allows us to run every training stage in a matter of minutes on a single laptop.

---

## The Formal Language & Verifier

The prover operates on algebraic expressions built from variables (`a, b, c`), constants (`0, 1`), and binary operators (`+`, `*`), rewritten by **8 equational rules**:

`add_comm` · `mul_comm` · `add_assoc` · `mul_assoc` · `distrib` · `add_zero` · `mul_one` · `mul_zero`

A theorem asks to prove `lhs = rhs` by chaining single-step rewrites and ending with `qed`:

```text
prove: (a+b)*c = (c*b)+(a*c)
(a+b)*c
= c*(a+b) by mul_comm
= (c*a)+(c*b) by distrib
= (c*b)+(c*a) by add_comm
= (c*b)+(a*c) by mul_comm
qed
```

An exact Python verifier parses each line and checks that every step is a single legal application of the named rule (in either direction, at any sub-expression), starting at `lhs`, ending at `rhs`, and terminating with `qed`. It returns both a **binary RL reward** (`0` or `1`) and a **structured failure reason** (e.g. missing `qed`, invalid tactic step, or valid steps ending at the wrong RHS).

---

## Synthetic Data Generation

We can generate arbitrary amounts of synthetic data by sampling random initial expressions and applying a series of random transformations. 

- **Rule-first random walks:** Starting from a random expression tree (capped in size so `distrib` doesn't blow up terms), each step samples a rule *first* and then a matching sub-expression, preventing high-fanout rules like commutativity from dominating. Non-simplifying reverse moves (`x → x+0`, `x → x*1`) are disabled during walks.
- **Loop erasure:** Whenever a walk revisits an earlier expression, the entire cycle is excised back to the first visit, turning the remaining `(start, end, steps)` tuple into a clean theorem with a loop-free reference proof.
- **Leak-free train/test split:** Each statement is hashed deterministically via `crc32` on the sorted pair `(lhs, rhs)` (~10% test), so symmetric theorems `a = b` and `b = a` always land in the same split.
- **Stage-specific formatting:** Pre-training uses longer raw rewrite chains (keeping loops, no `prove:`/`qed`) to teach legal local algebra; mid-training uses loop-erased theorems; SFT wraps `(prompt, proof)` in chat tokens (`<|user|>...<|assistant|>...<|eos|>`) alongside a binary completion mask.

---

## Model Architecture

A **4.4M-parameter** decoder-only Transformer implemented from scratch in `src/miniprover/model/`:

- **6 layers**, `d_model = 256`, **SwiGLU** FFN (`hidden = 704`), pre-norm **RMSNorm**, tied input/output embeddings
- **Grouped-Query Attention (GQA):** 4 query heads sharing 2 KV heads (`d_head = 64`)
- **RoPE** positional embeddings (`max_seq_len = 512`, `rope_base = 10000`)
- **50-token character-level tokenizer** (`uint8` memory-mapped shards) with `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|user|>`, `<|assistant|>`
- **Batched KV-cached generation** with left-padding masks (`pad_lengths`) shared between inference and RL log-prob scoring for zero train/inference mismatch

---

## Training Phases

Each phase builds directly on the previous checkpoint:

1. **Pre-training (`runs/pretrain_v1`):** Trained from scratch on raw rewrite chains (~25M tokens, `seq_len = 256`) using a **Warmup–Stable–Decay (WSD)** schedule (`3e-3 → 3e-4`), saving the step-1200 stable checkpoint as a branch point.
2. **Mid-training (`runs/midtrain_v1`):** Branched from the stable pre-training checkpoint (keeping optimizer state) and run through a 300-step WSD decay on an **80% theorems / 20% pre-training replay** mixture (~4.9M tokens) to teach proof syntax without forgetting base algebra.
3. **Supervised Fine-Tuning (`runs/sft_v1`):** Branched weights-only with a fresh AdamW (`3e-4 → 3e-5`), **prompt-loss masking** (gradients on proof tokens + `<|eos|>` only), and **RoPE context extension** from `256 → 512` tokens (~4.9M tokens).
4. **RL with Verifiable Rewards (`runs/rl_*`):** Online post-training from `sft_v1` (40 steps, `group_size = 16`, `ppo_epochs = 2`) comparing three critic-free group-advantage algorithms under an identical setup:
   - **Vanilla GRPO:** group std normalization, symmetric clipping (`0.2 / 0.2`), sequence-level loss, Schulman `k3` KL penalty (`0.04`).
   - **DAPO + Dr. GRPO:** drops std division (difficulty bias), token-level loss (length bias), Clip-Higher (`0.2 / 0.28`), `kl = 0`, and dynamic sampling to replace zero-variance groups.
   - **CISPO** (MiniMax-M1 / Leanstral): same as DAPO + Dr. GRPO, replacing PPO-clip with stop-gradient clipped importance weights so clipped reasoning tokens retain bounded gradients instead of being zeroed.

---

## Results at a Glance

Evaluated on the exact same **120 held-out test theorems** (`n = 16` samples/theorem, `temp = 0.8`, unbiased `pass@k` estimator):

| Stage | `pass@1` | `pass@4` | `pass@8` | `pass@16` | What changed |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Pretrain** | `0.0%` | `0.0%` | `0.0%` | `0.0%` | Knows local rewrites, never emits `qed` (`100%` missing `qed`) |
| **Midtrain** | `6.6%` | `10.6%` | `14.7%` | `21.7%` | Learns proof format (`missing qed` drops to `17.8%`) |
| **SFT** | `7.8%` | `14.6%` | `21.1%` | `30.0%` | Clean chat stopping (`3.3%` missing `qed`); solves every difficulty `1..6` at `k=16` |
| **RL — Vanilla GRPO** | `9.9%` | `18.8%` | `25.4%` | `32.5%` | KL anchor keeps diversity, but zero-variance groups slow learning |
| **RL — DAPO + Dr. GRPO** | `25.1%` | `29.4%` | `30.3%` | `30.8%` | Dynamic sampling + token loss triple `pass@1` and cut failing proof length in half |
| **RL — CISPO** | **`25.7%`** | **`32.1%`** | **`34.6%`** | **`36.7%`** | Best across all `k`, retaining 2× higher entropy than DAPO |

![4-stage pass@k scaling and failure-mode taxonomy](assets/results.png)

**Key takeaways:**
- **Each stage unlocks a distinct capability:** Pre-training builds algebra, mid-training teaches proof syntax, SFT establishes clean termination and broad `pass@16` coverage, and RLVR sharpens probability mass onto verified proofs (**3.3× `pass@1`** over SFT).
- **Modern RL fixes matter even at 4.4M params:** Dynamic sampling removes dead all-fail/all-pass groups, token-level loss cures failure-length inflation (`101 → 46` tokens), and **CISPO** outperforms PPO-clip on every `pass@k` while preserving 2× more entropy.
- **Emergent compression vs. mode collapse:** Qualitative inspection in [`notebooks/rl_and_report.ipynb`](notebooks/rl_and_report.ipynb) shows CISPO discovering valid **1-step proofs** for redundant 3-step reference theorems, while `kl = 0` RL collapses off harder genuine multi-step theorems (`len = 2, 4, 5, 6`) — highlighting the classic RLVR sharpening-vs-diversity trade-off.

Full training curves, ablations, difficulty heatmaps, and qualitative proof traces live in [`notebooks/`](notebooks/):
- [`notebooks/pretraining.ipynb`](notebooks/pretraining.ipynb) · [`notebooks/midtraining.ipynb`](notebooks/midtraining.ipynb) · [`notebooks/sft.ipynb`](notebooks/sft.ipynb) · [`notebooks/rl_and_report.ipynb`](notebooks/rl_and_report.ipynb)

---

## Quickstart

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --dev
uv run pytest
```

Reproduce the pipeline via the `miniprover` CLI:

```bash
# 1. Build data shards
uv run miniprover build-data --kind pretrain --tokens 40M --out shards/pretrain --workers 8
uv run miniprover build-data --kind midtrain --tokens 10M --out shards/midtrain --workers 8
uv run miniprover build-data --kind sft      --tokens 10M --out shards/sft      --workers 8

# 2. Train each stage
uv run miniprover train --config configs/pretrain/base.yaml
uv run miniprover train --config configs/midtrain/base.yaml
uv run miniprover train --config configs/sft/base.yaml
uv run miniprover rl    --config configs/rl/cispo.yaml

# 3. Evaluate on held-out test theorems
uv run miniprover eval --checkpoint runs/rl_cispo_v1/ckpt_000040.pt
```
