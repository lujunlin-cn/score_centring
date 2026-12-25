# EXP-002 v1.7 · R2–R4 execution freeze

Use the [reviewed code](implementation_audit.md) at commit
`466c30b094b913745a5de95a41b285d873df7cbe` and the [frozen protocol](protocol_freeze.md).
D22-C runs on the authorized two-card Harbin test instance in the rlqwen profile.
Use Python 3.12.13, torch 2.10.0+cpu, torch-npu 2.10.0, Transformers 5.5.4,
NumPy 1.26.4, veRL 0.9.1. The normalized source fingerprint of the
gsc11-six-6486504be6 dependency tree is
`c41b25a55b2da7b11882da5951db5508681556d188e6bbe874d3ed560fe8a00e`.
The executable SHA-256 is
`e3555af87cd766410a5f6f4bdcb8558c0ac4be2ad2277c5ca5247ca47f632dc7`.

The input hashes in paired.py bind the post-trained model and tokenizer via
weights.json, plus the D template, encoded prompts, split manifests and raw
questions. Runtime validation replays the template and checks the 256-question
schedule and RNG lists for each of 2026121401, 2026121402 and 2026121403.
R2 uses positions 0–7 and R3 continues through 31. The engineering step takes
validation positions 4–11. Evaluation uses validation positions 0–3.

The exact loss uses detached q directly. The earlier CPU JAX derivative
verification used the isolated runtime-v14-jax072/jax_cpu with NumPy 2.2.6
and the SHA-pinned original loss. The production path uses the algebraic
centered logit loss in objective.py for all arms. It calls tail-vectorized
fast_learner on width-two replay with Triton ordered attention and graph buckets,
eight causal backward intervals and FP32 accumulation. The 96-bit restriction
applies to the two packet interfaces. Count dense device transfers separately.
The shared sampler uses linked sampling with veRL CPU offload.

## Commands

Run from the repository root. The published zipapp is content addressed. A new
upload to the same path can be skipped when its hash matches.

```powershell
py -3.11 -X utf8 -B projects/generalized-score-centering/experiments/EXP-002/v1.7/code/build.py (Join-Path $env:TEMP 'gsc-d22-466c30b.pyz') 466c30b
hx put (Join-Path $env:TEMP 'gsc-d22-466c30b.pyz') hajimi2026/r1r4_test/gsc-d22-466c30b.pyz --profile rlqwen --resume --json
hx submit --profile rlqwen --cwd hajimi2026/r1r4_test --request-id d22-17-smoke-466c30b --json -- python3 -IBu gsc-d22-466c30b.pyz smoke smoke-002 e3555af87cd766410a5f6f4bdcb8558c0ac4be2ad2277c5ca5247ca47f632dc7
```

Require smoke-002 success, three real updates with positive signal, and fresh
process restore before running the following formal command.

```powershell
hx submit --profile rlqwen --cwd hajimi2026/r1r4_test --request-id d22-17-formal-466c30b --json -- python3 -IBu gsc-d22-466c30b.pyz formal run-001 e3555af87cd766410a5f6f4bdcb8558c0ac4be2ad2277c5ca5247ca47f632dc7
```

Require all three first-step restore receipts before update two. The controller
starts a fresh process for each update and another for restoration. It stops on
the first failed child. Recheck the request ID after a client timeout. For a
confirmed infrastructure interruption use the same run and bundle with a fresh
request ID and record the retry. The run directory is
`/root/work/filestorage/ckpt/exp002-v17-d22/run-001`.
Each sealed step retains arm checkpoints and packet and trajectory evidence.
Completion requires the 12 step seals, 12 reloads, 36 arm entries, both
evaluation endpoints, metrics.csv and complete.json. Output review is separate.
