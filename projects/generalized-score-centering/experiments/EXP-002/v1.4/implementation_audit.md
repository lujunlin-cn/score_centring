# EXP-002 v1.4 Implementation Audit

Status: **IN_REVIEW · NOT_READY_FOR_DEVELOPMENT**

This is the Codex-side independent implementation review. It is separate from
the GPT result audit and does not replace the required external code review.
The file intentionally does not contain `IMPLEMENTATION_PASS` while the live
three-pair smoke and replay receipts are missing.

## Scope

The review covered the v1.4 0.6B path, including `input14.py`, `worker14.py`,
`measure14.py`, `wires14.py`, `c23.py`, `gradient_c23.py`, `packet_codec.py`,
`stats14.py`, `job14.py`, and the CPU-only receipt checker. The v1.4 arm17
1.7B engineering branch was reviewed separately by its own seven-test suite.

The repository HEAD observed during this review was
`4499b953286cd55ba8ddc0935d290cec7fc18958`. The working tree contained
uncommitted v1.4 changes, so this SHA is recorded for provenance and is not a
claim that the working tree is identical to the commit.

## Local verification

- `py -3.11 -B -m unittest discover -s verification -p test_measure14.py -v`
  passed 4/4.
- `py -3.11 -B -m unittest discover -s verification -p test_wires14.py -v`
  passed 5/5.
- `py -3.14 -B -m pytest -q -p no:cacheprovider verification/test_stats14.py`
  passed 38/38.
- `py -3.11 -B engineering/arm17/test_arm17.py -v` passed 7/7.
- `py -3.11 -B code/input14.py` reproduced the pinned development ID
  `ec2ec34fb64c2b93c0f5a36f5fd726de786557a4b8592bb98de1548a29caf7fe` and
  manifest SHA-256
  `408473434e92b9cc3a337e637e51c0d24c2c066e2c7504b130c7d026efb339a1`.

The tests exercise integer packet round trips, finite conditional laws,
independent replicas, TOP32 tie ordering, full-vocabulary score rows,
segmented causal VJP accumulation, 12×12 Gram construction, signed
cross-term identities, byte/call accounting, bootstrap indexing, deletion
sensitivity, malformed receipts, overflow rejection, and checkpoint/recovery
transactions.

## Positive findings

1. The input builder binds v1.2 snapshots, author file hash, question IDs,
   exact prompt rendering, and the fixed 24-question development slice.
2. The packet codec uses integer combinadic ranks and rejects out-of-range
   96-bit packets. The decoder receives only packet bytes and public dimensions.
3. The C23 auxiliary law is evaluated in log space. Winner and conditional
   streams are domain-separated and keyed by semantic question, seed, phase,
   group, replica, position, and purpose.
4. `measure14.py` serializes payloads before VJP, keeps the full causal history,
   accumulates gradients in FP32, and computes the Gram in tiled FP64.
5. Constant-reward groups preserve the original trace and payload evidence but
   produce an exactly zero Gram. The engineering smoke override is explicit and
   cannot alter the recorded rewards.
6. `stats14.py` checks matrix symmetry, positive semidefiniteness after scaling,
   zero-vector cross terms, payload charges, Gram identities, invalid bootstrap
   denominators, and incomplete coverage.

## Blocking findings before live execution

1. No complete v1.4 three-pair smoke/replay receipt has been independently
   checked. The required evidence is one immutable freeze, three seed journals,
   initial and fresh-process replay records, payload hashes, full VJP timing,
   `metrics.csv`, `report.md`, and `complete.json`.
2. The legacy `engineering/launch_smoke14.py` and `run_slot14.py` are an older
   worker14 launcher with hard-coded paths and a separate run identity. They
   must not be used as the v1.4 controller unless the release-specific
   `code/job14.py` entry is used instead.
3. `worker14.collect()` checks row and seed seals but does not itself prove that
   every replay directory contains a fresh process, matching payload hashes,
   or a replay receipt. `job14.py` must call `verify_boundary()` for every seed
   and every replay attempt before publishing smoke success.
4. The live worker needs a persistent JAX 0.7.2 CPU runtime and the pinned
   `losses.py` hash. A process-local `/tmp` runtime is insufficient after a
   task restart. The task must stage and hash the runtime on the project share.
5. The live release must record the actual six physical 910B2 IDs and the
   logical mapping `(0,1)`, `(2,3)`, `(4,5)`. The container may expose host IDs
   in a different order, so the mapping cannot be inferred from host IDs alone.
6. `job14.py` currently queries both the `triton` import and a distribution
   named `triton`. The Ascend image may expose `triton-ascend` without a
   `triton` distribution. The final release must record the observed import
   version/path and handle that packaging distinction without weakening the
   required torch, torch-npu, transformers, and verl checks.
7. Long-running development must use the approved training-task launcher. A
   short smoke command submitted through `hx` is not evidence of a persistent
   training task unless the task manifest and restart policy are recorded.

## Gate decision

The local implementation is suitable for a release candidate and its CPU
regression tests pass. The implementation gate remains **NOT READY** until the
blocking live evidence is present and independently checked. No 24-group
development run or 1.7B formal training should be started from this review
alone.

## Required next evidence

The next audit revision may add `IMPLEMENTATION_PASS` only after a fresh run
directory proves all three pairs, at least one new-process replay per seed,
nonzero mixed-reward VJP, exact trace/probability/packet equality, persistent
JAX provenance, actual device mapping, and a release-specific execution freeze.
