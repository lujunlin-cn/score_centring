# EXP-002 v1.6 R1–R4 report

**WITHDRAWN · FAILED for D22-C.** The text and raw files below are historical records only.
Independent orthogonal changes to each group's basis leave its Gram unchanged but
change the sum across groups. RUN-002 therefore provides no batch or trajectory
evidence. R1 averaged two vectors before squaring and assigned a cosine to zero
gradients. The joint timing cannot identify per-arm costs. All numerical claims
below are withdrawn. See ../v1.7/protocol_freeze.md for the replacement experiment.
The isolated JAX engineering retry j-02857e5c887439d49dfe16a5f837 returned 0
after 20 VJPs on one selected prompt. The teardown logged 107004 warnings.
Its five-direction Gram is a smoke artifact only.

## Status

**PARTIAL**

The test environment implementation and the available archived-receipt run are
complete for the observed 35 mixed full-Gram groups. The frozen target was 144
groups and four paired updates per seed. The local archive supplied 35 mixed
groups, so the missing groups were not fabricated or recycled.

## Environment execution

- Instance: `dl-498b8f9679563a3282887d38768de58a-0`
- Profile: `rlqwen`
- Region: Harbin Ascend 1
- Devices: two Ascend 910B2 cards, visible as physical 7 and 4
- hx CLI: 0.4.3
- Remote R1/R2/R3/R4 script chain: exit code 0
- NPU SGD integration smoke: exit code 0
- Post-run device query: both cards healthy and idle

The NPU smoke only verifies the optimizer update path on a small parameter
tensor. It is not a full Qwen3-1.7B VJP.

An additional real-model VJP smoke loaded the Qwen3-1.7B sampler and learner and
reached packet encoding. It stopped in the author-tail helper because the test
image lacks `jax`. The job is recorded as FAILED and excluded from every R1–R4
aggregate. This is the remaining environment dependency for a true model-side
paired VJP run.

## R1

Thirty-five mixed groups were checked from full 12×12 Gram receipts. The
minimum-rank Euclidean realization gives the following mean diagnostics.

| method | direction cosine | gradient MSE | relative update-norm error |
| --- | ---: | ---: | ---: |
| MC6 | 0.9628479 | 1,623,082.70 | 0.0579894 |
| C23 | 0.9766574 | 970,115.36 | 0.0352124 |

C23 has the lower update error and higher direction cosine on the observed
receipts. These are Gram-exact geometry results, not a new learner-side VJP.

## R2 and R3

One paired update was run for each of the three seeds using eight mixed groups
per seed. MC6 and C23 used the same groups and maintained separate states. The
trajectory is marked `gram_exact_surrogate`. The four-update R3 target remains
unfilled because the archive does not contain 32 mixed groups for every seed.

The observed mean direction cosine was 0.9935486 for MC6 and 0.9959476 for C23.
The mean update-norm error was 1.9439896 for MC6 and 0.9471569 for C23 in the
realized geometry.

## R4

Measured costs were copied from 35 sealed group receipts. Total measured wall
time was 56,892.0967 seconds. The records retain sample time, serialization,
Gram time, conditional-resampling count, wire bytes, audit bytes, and JSON
serialization bytes. R4 remains partial at 35/144 groups.

## Interpretation

The available evidence supports the restricted statement that C23's lower
fixed-trajectory Gram risk produces a closer one-step SGD direction in an exact
Gram realization. It does not establish a full-model multi-step training gain.
Completing R3 and replacing the surrogate with model-side paired VJPs require
additional mixed full-Gram receipts and a new execution freeze.
