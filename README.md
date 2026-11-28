# MiniProver
> A minimal version of a Lean-inspired theorem prover from scratch with torch.

In this project, we develop a theorem prover for algebraic expressions from scratch.
Theorem proving is is amenable to pre- mid- and post-training, which allows us to learn about modern LLM training techniques and architectures, and it allows us to generate a lot of synthetic data and verified rewards. 
To make it simple, we have taken a Lean-inspired syntax to write algebraic proofs that are easy to evaluate directly with python, removing the need of supporting Lean, while preserving the main principles.

The proofs look like this:
```
prove: (a+b)*c = (c*b)+(a*c)
(a+b)*c
= c*(a+b) by mul_comm
= (c*a)+(c*b) by distrib
= (c*b)+(c*a) by add_comm
= (c*b)+(a*c) by mul_comm
qed
```