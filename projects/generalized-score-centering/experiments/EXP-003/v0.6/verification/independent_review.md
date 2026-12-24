# EXP-003 v0.6 Independent Implementation Review

## Review identity

- Reviewed commit `f99c795af8b1d5db9593f242b793d6c3b95751a4`.
- Reviewed release directory `_tmp_exp003_v06_release_f99c795`.
- Release manifest SHA-256 is `b45fbc1811050a79aa84672167c2ea20baa1f7b2bec781b2a29bdcc5a8eaf15f`.
- The release contains the runner, worker, public message decoder, pinned v0.5 source runner, pinned author JAX entry, analysis module, protocol, launcher, and frozen `author_test.jsonl`.

## Software conclusion

**PASS for software and CPU checks.** Hardware acceptance depends on the two-card run and its receipts.

All 12 manifest members matched the Git tree or the frozen Countdown dataset. The four pinned message modules matched their SHA-256 values after LF normalization. The three v0.5 completion seals, prompt digests and 72 question records passed the source loader on the D-drive backup. On Windows the loader check supplied an empty module for the Linux-only `fcntl` import. This check read source evidence and never exercised a filesystem lock. The three blocks contain 121,847, 116,128, and 110,057 valid response tokens. Independent digest reconstruction from the archived v0.3 file index matched the model and tokenizer pins. The live device gate hashes the actual files.

The worker call chain is complete. `run.py` starts a separate source replay process for the sampler and CPU probability rows, creates nested conditional messages, starts two isolated NPU workers, and waits for both stage barriers. `engine.py` covers all 15 directions across four parameter stages and four width-two lanes. The shared memory contains the complete direction-by-stage gradient sums. The worker receipts require the expected direction partition, four parity records, 443 tensors, 14,768,307,200 parameters, matching signatures, finite Gram values, and the 2e-6 same-weight probability gate.

The reference path is pinned to the author loss. `original_sc.py` calls `wires14._author_derivative`, which checks the fixed `losses.py` digest and the JAX 0.7.2 CPU backend. The isolated process differentiates the full-vocabulary reference loss. The NPU worker uses that L0 derivative, public 96-bit messages for MC6 and the five prefixes, and a separate 72-byte oracle per replica. On 400 synthetic rows covering support sizes one through six, two replicas and five prefixes yielded 4,000 matching conditional histograms using the alternative Generator.choice path. The m=23 packet bytes matched, and the decoded scores agreed numerically with v0.5. The signed representation of zero can differ. A separate full-vocabulary check validated all 15 weighted directions and padding with a supplied reference derivative.

The fixed-trajectory risk decomposition uses the stored binary64 Gram entries lifted through `fractions.Fraction`. The algebraic residual is required to be exactly zero. In a direct vector check, 199 random cases and an all-zero case agreed within absolute error 1e-12 across six redraw counts. The statistical module uses PCG64 seed `20261224`, shape `(5000, 3, 24)`, and computes ratios and reductions after paired question resampling. Its index digest is `06f9da94297c86b5edd5cac667637dfc7ef7fb6d21c420a43caec46ed7c5886e`. An independent multiplicity-weighted calculation agreed across all 37 metrics, including heterogeneous and zero denominators. The expected CSV record counts are 148 for metrics and 185,000 for bootstrap. As a regression check only, the archived v0.5 Gram endpoints reproduced the 31.2377% reduction and 4.4802% within-support ratio.

The launcher records a process-level `exit.json`, preserves stdout, and separates smoke output from confirmation output. The main runner writes per-attempt, per-group, per-seed, and aggregate receipts. The aggregate is published under an exclusive finalization lock and is idempotently rechecked on later invocations.

## Real-machine smoke completed

The real two-card S1 group-003 smoke completed with `SMOKE_COMPLETE` and shell `exit_code=0`. It replayed the frozen 2,870-token trajectory, executed 240 VJP calls across the four parameter stages and four width-two lanes, produced four Gram stage receipts, passed the same-weight probability gate, and replayed the nested stream boundary before sealing. The detailed receipt is [real_smoke_receipt.md](real_smoke_receipt.md).

## Formal checks still required

The following checks must succeed before the implementation can be called execution-complete.

1. The S1 full-length group-003 smoke must finish with `SMOKE_COMPLETE` and a sealed `smoke_receipt.json`.
2. Both NPU workers must exit successfully. Verify seven and eight directions respectively, with 112 and 128 stage and lane VJP calls, four parity records each, complete parameter coverage, matching signatures and the finite joint Gram.
3. The full-length replay must reproduce the v0.5 trace and all original packet hashes before any VJP starts.
4. The smoke boundary replay must reproduce its nested stream hash after the first sealed group.
5. Check the development job's hx terminal state and launcher `exit.json` against the invoked seed and release. Retain any unavailable scheduler field as unknown.
6. Check for integrity failures and retain any interrupted attempts separately from sealed groups.

The device gate covers S1 group 003, a 2,870-token mixed-reward trajectory. The confirmation launcher recomputes this group in a separate directory.

## Recovery and retry semantics

Per-group publication is atomic. A process resumes only from a contiguous sealed prefix and replays the latest completed boundary before continuing. The seed process writes progress while it owns the lock. An immutable attempt record follows device validation. The launcher's EXIT trap records the shell exit code in `logs/<seed>-*/exit.json` on orderly shell termination. A hard kill can leave the exit receipt absent.

Use the same release, seed, run, and output root after infrastructure interruption. The parent refuses to continue when `integrity_failure.json` exists. A ValueError or ArithmeticError detected in the parent triggers that marker. A child failure can arrive as RuntimeError or CalledProcessError and leave only the log and failed progress. Limit automated recovery to infrastructure interruptions and inspect the logs of any failed attempt before accepting recovered results.

## Dispatch recommendation

The release is eligible for all three confirmation jobs once the full-length smoke and recovery checks above pass. The v0.6 result audit follows completion of the three formal seeds and aggregation.

