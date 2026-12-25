# EXP-002 v1.7 R3–R4 independent result audit

The frozen R3–R4 run is **COMPLETE**. The archived evidence and reported tables
pass the independent review. R3 passes the frozen directional criterion.
R4 records the costs of this execution and shows substantial host-side timing
variation. Verification of the full D: checkpoint copy and the supplemental
NPU replay remains open.

## Evidence and protocol

- The D: archive at `D:/Score_centring/exp002-v17-d22/d22-run-001-full.tar.gz`
  has SHA-256
  `2e1c58305407cc73ab2183a10e9fe177c54523229b20aba73e0647ba2e21a014`.
  The identity matches the [execution freeze](../../../execution_freeze_training.md)
  for Qwen3-1.7B, three seeds, four optimizer updates per seed, and three
  independent learner states per seed. The shared sampler uses the fixed
  initial behavior policy.
- The controller `j-d79696f73929372953965b40b6cb` finished at
  2026-12-25 13:51:47.931 UTC. The CPU checkpoint verifier
  `j-1531e9dce9184bfb00bb56789bce` finished at 13:53:36.389 UTC.
  Both job receipts show exit code zero and empty stderr. The actual stdout
  and stderr file sizes and SHA-256 hashes match both job receipts.
  The controller stdout matches all 12 step seals and 12 fresh-process
  reloads. It reports completion and the positive directional outcome.
  All 12 CPU stdout records equal the archived displacement proofs.
  The CPU source hash matches the job receipt after LF normalization.
- The [independent verifier](../../../verification/independent_r34.py)
  checked the frozen schedule and held-out split, verified the four tokenizer
  files, decoded and regraded 1,344 responses from raw token IDs, rederived
  rewards and centered advantages, and reconciled 96 training groups and
  72 evaluation groups. The training denominator is 411,208 response tokens,
  with 353 correct responses out of 768 and 47 mixed-reward groups out of 96.
  All 36 arm entries match their paired batch and checkpoint identities.
  For every training packet, both 96-bit representations decode to the same
  support and six-hit histogram. The archive verifies recorded RNG and q
  bindings. Regenerating q and the auxiliary draws from the model is part
  of the supplemental NPU replay.
- The 12 CPU proofs verify realized FP32 displacement and FP64 geometry
  against the checkpoint tensors on the compute host, including full
  parameter coverage and checked checkpoint hashes. The portable archive
  contains the proofs and seals. The local copy of the checkpoint tensors
  requires its own byte-for-byte inventory check.
- The official verifier passed with CPython 3.12.16. With CPython 3.11,
  the official verifier's exact floating-point equality is sensitive to
  the different summation implementation. The independent CPython 3.11
  verifier uses stable summation and explicit numerical tolerances. It
  confirmed all fields in the final [metrics](metrics.csv), [costs](costs.csv),
  [contrasts](contrasts.csv) and [run manifest](run_manifest.json).

## Verified R3 finding

Distance is squared Euclidean distance in full FP32 parameter space to the
independently evolving full-vocabulary learner, L0. The pooled reduction
divides the total conditional-redraw (C23) distance by the total six-draw
Monte Carlo (MC6) distance, then subtracts that ratio from one.

| Update | MC6 mean squared distance | C23 mean squared distance | Pooled reduction | Seeds improved |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 7.044525e-06 | 4.256575e-06 | 39.576% | 3/3 |
| 2 | 1.625877e-05 | 9.334315e-06 | 42.589% | 3/3 |
| 3 | 3.121097e-05 | 1.949563e-05 | 37.536% | 3/3 |
| 4 | 3.987428e-05 | 2.493063e-05 | **37.477%** | **3/3** |

At update four, the per-seed reductions were 43.428%, 42.303%, and 32.030%.
Their sample standard deviation was 6.281 percentage points. The pooled
realized one-update squared displacement error at step four fell by 35.257%.
These estimates support the prespecified four-update trajectory claim
under fixed behavior. Three seeds give descriptive evidence, and later
steps include the effects of the arms' differing learner states.

| Held-out endpoint | Full-vocabulary L0 | MC6 | C23 |
| ---: | ---: | ---: | ---: |
| 1 | 44/96 | 48/96 | 42/96 |
| 4 | 50/96 | 48/96 | 43/96 |

Eight responses were sampled per prompt on the same four held-out prompts
per seed. At step four, the C23-minus-MC6 correct-count differences are
−3, +1, and −3 out of 32 by seed. The paper can report these descriptive
reward measurements and the parameter geometry. Evidence for improved
reward, convergence, or behavior under independent online rollouts
requires a separate experiment.

## Verified R4 costs and timing limits

- The paired run spent 22,543.12 s in the sum of measured joint update
  intervals. The controller took 28,270.45 s from start to success,
  including initialization, validation and restoration. MC6 and C23 each
  used 4,934,496 logical message bytes at 12 bytes per valid token.
  Each arm measured 127,770,156,640 host-to-device bytes and 82,587,598,848
  device-to-host bytes in the learner path. Those bytes include dense
  buffers and are outside the logical message count.
- The total attributed time was 12,423.77 s for MC6 and 9,059.04 s for C23.
  The raw C23−MC6 paired sum was −3,364.72 s, with a median of −51.29 s
  per paired update. The sum stays negative in every leave-one-pair-out
  check (−3,378.67 to −2,342.08 s). With the measured optimizer time
  subtracted from both arms, the difference is +737.26 s. This component
  sensitivity is descriptive. It changes no frozen statistic. Total
  conditional redraw time was 150.75 s. The squared displacement
  improvement per extra second is undefined under the frozen definition
  because the observed incremental cost is negative.
- The UTC logs verify unusually long MC6 optimizer windows across all
  fourth steps (1,154.64 s, 1,083.56 s, and 927.25 s). S1's last backward
  event at 11:10:15.145055 UTC and updated event at 11:30:39.981432 UTC
  are 1,224.84 s apart. Subtracting the optimizer, gradient transfer
  (2.06 s), and checkpoint (22.11 s) leaves 46.03 s for unallocated
  work, including parameter cloning, geometry and hashing. The timer
  covers gradient normalization and clipping, host tensor copies and
  reductions, SGD, BF16 projection and device synchronization. The
  wall-clock evidence establishes a real elapsed-time difference.
- Separate same-instance samples at 13:21:53–13:22:03 UTC fall between
  S3's last MC6 backward event and the corresponding updated event.
  The 10.006 s window recorded 52.92 process system CPU seconds, zero
  additional user CPU seconds, 14,853 additional minor faults and no
  change in process I/O or cgroup CPU throttling counters. The
  host-wide counters increased by 70 compaction stalls and 47 movable
  allocation stalls. Realtime and raw monotonic elapsed time differed
  by 42 microseconds in that window. These observations support memory
  allocation and page-management activity during the S3 stall. Direct
  attribution to an optimizer sub-operation, or to the S1 stall,
  remains open. MC6 and C23 both use the same optimizer implementation.
- Arm order was fixed, and optimizer and packet-decoding latencies were
  variable. The raw timing contrast measures the observed paired run.
  The run supports a trajectory improvement at equal logical message size.
  It provides insufficient evidence for an algorithmic throughput gain.

## Reproduction and remaining checks

The complete archive and frozen inputs are under
`D:/Score_centring/exp002-v17-d22/`. Run
`py -V:Astral/CPython3.12.16 -B code/check_training.py <archive> full` and
`py -3.11 -B verification/independent_r34.py <archive> --inputs <frozen_inputs> --report-dir <r34>`
from the v1.7 directory. The
[timing verifier](../../../verification/timing_audit.py) takes the archive
and the two snapshot files `cpu01.json` and `optrace01.json` under
`D:/Score_centring/transfer/r34/`. Keep the full-checkpoint inventory,
168-group regeneration evidence and controlled optimizer timings as
supplemental checks.
