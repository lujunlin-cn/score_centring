# EXP-003 v0.6 implementation audit

## Scope

This audit covers the v0.6 fixed-trajectory nested conditional-resampling runner. It does not replace the v0.5 result audit.

## Frozen inputs

- All 72 v0.5 question groups, 576 responses, rewards, sampler rows, prompts, and original MC6/C23 packets are read-only inputs.
- The runner validates the v0.5 per-seed completion seal, every row hash, packet hash, prompt trace, model digest, tokenizer digest, and four parameter-stage layout.
- The model is Qwen3-14B with 14,768,307,200 parameters and 443 tensors. No parameter update is performed.

## Estimator coverage

Each mixed-reward question produces fifteen full-parameter directions: L0, two MC6 replicas, two conditional-mean replicas, and two replicas for each of C1, C2, C5, C11, and C23. L0 uses the frozen full-vocabulary behavior row. MC6 and all conditional prefixes use the frozen wire decoder. The C23 prefix is checked byte-for-byte against the original v0.5 C23 packet.

## Numerical and integrity gates

- Full parameter coverage is checked against 14,768,307,200 parameters and 443 tensors.
- Each worker checks learner/sampler probability agreement at `2e-6` on every valid position.
- Every Gram must be finite, symmetric, positive semidefinite within the frozen correlation tolerance, and have zero rows for zero gradients.
- Risk identities are evaluated with `fractions.Fraction` values constructed from the stored binary64 Gram entries. A nonzero algebraic residual stops the group before publication.
- A group is atomically published only after its trace, original messages, conditional messages, nested arrays, Gram, summary, and seal are present.

## Recovery and automatic completion

The runner resumes only from contiguous sealed groups. It replays the latest completed group's trajectory and nested random stream before continuing. A failed run writes `progress.json` with `state=FAILED` and the error. After each seed reaches 24 sealed groups, it writes `complete.json`. Any seed process may run finalization. Finalization returns `WAITING_FOR_SEEDS` until all three seals exist, then automatically writes screening, cost, bootstrap, metrics, report, and run manifest files.

## Tests run before dispatch

`python -m unittest discover -s experiments/EXP-003/v0.6/tests -v` passes seven tests. The code and release builder pass Python compilation and `pyflakes` with no findings.

## Known scope limits

The real smoke must still validate the pinned 14B model, full segmented VJP, and two-card NPU behavior. The v0.5 precision probe remains an engineering receipt for its stated one-prompt scope and is not promoted to an end-to-end error bound.
