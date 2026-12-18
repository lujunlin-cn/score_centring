# EXP-002 v1.4 Report

## Status

**COMPLETE for the frozen 0.6B development phase.** This phase is a zero-update fixed-A32 diagnostic. It does not establish a multi-step training result.

## Execution

- Single host, one container, six Ascend 910B2.
- Physical devices `0,1,2,4,5,7` in this restarted development environment.
- Logical pairs `0,1`, `2,3`, and `4,5`.
- Source commit `7f8a90178d68d3cdf818c8958ae082709ad324ae`.
- Release SHA-256 `2336b72c452fbb8d3878711d585b583e49b4c01d988e01007d020f0931ac64b8`.
- RUN-003 execution identity `5f145e497e690e3784c1491d2ec571b12c79fda1cf260ba7a29c82b7bf307fbe`.
- 24/24 groups, 192 responses, 49,126 valid tokens.
- Three seed seals and 432 full-parameter VJP calls passed independent CPU verification.
- Pinned tokenizer verification passed on the remote checker.

## Main result

| Comparison | Seed gains | Equal-seed gain | 95% paired bootstrap CI |
|---|---:|---:|---:|
| C23 vs MC6 | 33.2726%, 24.6618%, 30.6265% | 30.0944% | 24.3003% to 37.2395% |
| DC23 vs DMC6 | 33.4522%, 24.7932%, 30.9405% | 30.2769% | 24.5503% to 37.3395% |
| MC6 vs Ptail | 63.6194%, 75.3332%, 30.6128% | 66.8515% | 52.0732% to 75.8791% |

All 5,000 bootstrap resamples were valid. No path flip occurred. The independent report labels these comparisons **DESCRIPTIVE**.

The aggregate C23 MSE was `91011.5144`, compared with MC6 `130192.0307`. The aggregate C23 normalized MSE was `0.1101847` of reference energy, compared with MC6 `0.1576192`.

## Rewards and coverage

| Seed | Correct responses | Mixed-reward groups | Valid tokens |
|---|---:|---:|---:|
| 2026121401 | 6/64 | 4/8 | 17,648 |
| 2026121402 | 5/64 | 3/8 | 18,317 |
| 2026121403 | 4/64 | 2/8 | 13,161 |

No synthetic engineering reward group was used in development. The C23 and MC6 packet checks found 98,252 histogram pairs, 33,666 independently reproduced conditional resamples, and zero invalid resamples. Eight rounding-sensitive records and 677 undisclosed-tail records were retained as diagnostics.

## Interpretation

The frozen fixed-trajectory, zero-update result supports the conditional residual-count prediction for this Qwen3-0.6B A32 snapshot. The two numerical paths agree in direction. The result does not demonstrate a policy-gradient training improvement, a multi-step SGD improvement, or a result for 1.7B or 14B.

The theory appendix predicts this type of fixed-map behavior. It also states the limits caused by changing logits, parameter updates, clipping, and independent support changes.

## Gate decision

The 0.6B development evidence is complete and suitable for independent result audit. It is sufficient to justify an independently frozen 1.7B fixed-trajectory replication if the researcher approves that new protocol. The 1.7B arm17 checkpoint branch remains blocked until its corrected release receives a new independent audit and real-machine smoke.

## Evidence

- Independent verification output: `verification/replay006/` for RUN-006 smoke and `engineering/run003_extract/verify003/` for this development run.
- Development archive: `engineering/run003_evidence.tar.gz`, SHA-256 `f006ead582318d19994f619d811aec24c52be03bae2eea81da5c292f95e49d90`.
- Remote checker SHA-256 `292ddb45934c093fb0b60c18a691d90e76b3b013926a711fa009ebcba2d7e836`.
