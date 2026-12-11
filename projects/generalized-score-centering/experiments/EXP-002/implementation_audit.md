# EXP-002 Independent Implementation Audit

2026-12-11 · GPT static re-review approved proceeding to the integrated smoke. The review checked sequence-logit alignment, objectives, conditional centering, HT weights, cluster resampling, variance Gram normalization and checkpoint replay. The initial review identified cross-device diagnostic p0, missing q replay hashes and incomplete optimizer recovery checks. The revised source computes p0 and pk on the same learner device and forward mode, records all replay identities, and tests complete masters and AdamW moments and the subsequent update.

The launch script runs the actual shared-zero diagnostic path on both models before authorizing the formal chain. It verifies both integrated smoke outcomes, the 22,000-group corpus audit, and the source hashes, and records a failed readiness gate as `BLOCKED`. The small-sample diagnostics remain exploratory per the frozen protocol. Independent result audit follows the run.

## Sampler normalization retry

On 2026-12-11 at 09:23 China Standard Time, the first formal attempt on `4318c3afd2567a66761e8a63127054ad535dff8e` stopped before recording its first rollout group. The FP32 probability row-sum error was `2.0265579223632812e-6`, above the existing `2e-6` check. The original execution freeze, smoke results, manifest, outcome and console are archived with the [first attempt](runs/launch_verification/attempt_4318c3a/).

GPT independently reviewed the correction in `020c9cf431a32c630969ffc90be8901b6ace552b` and approved target-host smoke. The sampler now normalizes each FP32 weight row before passing it to multinomial and retains that same row for replay and conditional centering. The stored-row check continues to enforce `2e-6`. Smoke reproduces the first formal group using the pinned corpus, seed, sampler and response cap. The isolated retry requires both smoke passes, a fresh execution freeze and both shared-zero probes before formal training. Learner-only evaluations normalize their rows and do not retain full-vocabulary probability archives or report a row-sum error.
