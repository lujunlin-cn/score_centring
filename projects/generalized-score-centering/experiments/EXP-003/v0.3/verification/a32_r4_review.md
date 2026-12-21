# EXP-003 v0.3 · independent R4 implementation review

2026-12-22 Beijing time, GPT independent re-review of [the original findings](a32_review.md).
Training code `16ebf7ccd8ac257d2b2064bcfc9489441865f0bf`, dispatch descriptors
`e2714fc9d546ec3f779edff1939e6f6b122dc688`, release
`a1f5d19a25150e60bbb4af67aec39f5210dd219c47ef14b19e5be74eab661d19`.

**PASS for the A32 computation and first-step replay path.** Formal dispatch
requires the recovery and retention controls below in the execution freeze.
The second commit adds only four dispatch JSON files. I checked each command
against its template, release and Git pins, distinct seed root, high priority,
two cards and 20 retries.

## Findings against 8e532cf

1. `long14.forward_stage_long` and `parity14.compare_rows` apply the 2e-6
   coordinate tolerance at equal initial weights. Later updates retain the
   full q integrity checks and log policy lag. Every valid token contributes
   to the denominator, including constant-reward groups.
2. `layer14._load_stage_parameters` binds CPU FP32 masters to the global keys
   of `stage_parameter_map` before projection. The four-stage layout tests
   cover 443 tensors, including stages starting at layers 9, 20 and 31.
3. `train11._batch` carries the empty streak. I exercised the original
   `training.check_update` with 0 and 64 correct, each with zero mixed
   groups. Both stopped before update four. A mixed batch reset the streak.
4. The first update executes a fresh Python interpreter via `os.execv`,
   which can preserve the OS PID. It loads all four FP32 shards before
   replaying eight complete groups. The supplied R4 job record
   `j-80a0fcd78388b56bc17b29543832` reports exit 0 and
   `REPLAYED 2026121401 1` after a 40,399-token update. Separate projection
   evidence belongs with the live acceptance records. My review used the
   supplied log and local files.
5. The ordinary interrupted-step path passed the fault probe below. A narrow
   gap remains between atomic checkpoint publication and step completion.
   The external launcher must repair that gap before invoking the runner.
6. Each milestone contains 59,073,228,800 bytes of FP32 tensors. Four retained
   milestones per seed require 708,878,745,600 bytes in total. With the
   reported 735,870,713,856 bytes free the margin is 26,991,968,256 bytes
   before metadata, logs and any interrupted partial shard writes. Keep
   step 1 until step 8 is valid, retire its temporary tensor payload after
   verification and retain all receipts. Retaining all 15 full payloads
   requires 886,098,432,000 bytes. Track free space and interrupted writes.

## CPU verification

From the repository root on Windows, Python 3.11 returned exit 0 and
34/34 passing tests in 10.355 seconds.

```powershell
py -3.11 -B -m unittest discover -s projects/generalized-score-centering/experiments/EXP-003/v0.3/tests -p 'test_*.py' -q
```

I ran a separate in-memory Python probe using the four tiny CPU shards,
traces and deterministic SGD steps from `tests/test_state14.py`. I saved
the step-8 checkpoint with `state14.save_checkpoint` after eight updates,
leaving the journal without `complete.json` and `metric_08.json`.
`_checkpoint_steps` already selected 8. I simulated the dispatcher's
roll-forward by publishing the step receipt from the saved checkpoint and
matching trace digest, then the metric from `steps/step_08/update.json`.
Twice I created an unsaved step 9 with stale timing, a partial step 10 and
a torn ledger, and invoked `_quarantine_unsealed(root, 8)`. The probe used
distinct timestamps 1000 and 1001. Both attempts preserved the eight
committed ledger rows and moved all post-milestone records out of the way.
Restoring via `_restore_checkpoint` and applying update 9 gave exact
`torch.equal` for all four FP32 tensors versus continuous execution.

```text
DISPATCH 2026121401 high
DISPATCH 2026121402 high
DISPATCH 2026121403 high
STOP-4 0
STOP-4 64
UNWRAPPED_CRASH True True
QUARANTINE ['metric_09.json', 'metric_09_01.json', 'metrics_1000.jsonl', 'metrics_1001.jsonl', 'orphan_step_09', 'orphan_step_09_01', 'orphan_step_10', 'orphan_step_10_01']
RECOVERED FP32 STEP 9 EXACT
```

## Dispatch conditions

The preflight must check the execution identity and continuous history,
roll forward only a verified sealed step using its existing update,
preserve the streak, and set `GSC_REPLAY_LAST=1` for external restarts.
The bare runner can quarantine the last valid traces if a sealed step
lacks its completion marker. A missing metric can reset the streak.
Record the approved dispatch and temporary retention rule separately from
the historical draft. The CPU probe exercised the repair sequence directly.
The parent coordinator owns the final launcher and live storage verification.
