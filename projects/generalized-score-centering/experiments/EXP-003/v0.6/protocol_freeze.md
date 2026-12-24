# EXP-003 v0.6 · D14-A nested conditional-resampling risk curve

**Protocol Freeze.** This is a fixed-trajectory mechanism follow-up to EXP-003 v0.5. It retains the same 14B post-trained parameter point, question blocks, rollouts, rewards, sampler rows, auxiliary six-draw supports, and message keys. It performs no parameter updates and creates no new held-out sample. It adds gradient reconstructions from nested prefixes of the existing 23 conditional-redraw stream.

## Research question

For each observed six-draw support, does the full-parameter conditional residual risk from (m) independent conditional redraws follow the predicted (1/(m+1)) curve, and how does its finite sample deviation relate to the total gradient reconstruction error?

## Frozen inputs

- EXP-003 v0.5 RUN-001 inputs, all 72 sealed questions, 576 responses, 3 disjoint 24-question blocks, trace, reward, detached behavior row, and learner state.
- The original v0.5 auxiliary key and uniforms. Recreate and validate the exact original MC6, C23, and (U_q) packets. The nested (m=23) packet must equal the v0.5 C23 packet byte for byte.
- Same pinned 14B post-trained model, tokenizer, prompt, JAX loss, Ascend runtime, two-card worker topology, full 14,768,307,200-parameter coverage, token-level coefficients, and stopped sampler probabilities.
- Model updates remain zero. The new output directory is distinct from v0.5. The old run is read-only.

## Estimators and directions

For each of the two original replicas per question, preserve the six original labels and counts. Recreate cumulative prefixes from the same 23 conditional redraws. For (m\in\{1,2,5,11,23\}), decode the original six counts plus the first (m) conditional histograms, divided by (6(m+1)). (m=0) is the original MC6 histogram. (U_q) is the exact conditional mean on that replica's original support.

Compute 15 joint full-parameter gradient directions per question: L0; MC6 replicas 0/1; (U_q) replicas 0/1; and (C_m) replicas 0/1 for each positive (m). Use the frozen full-sequence token weights and group centering. Preserve all questions, including constant-reward groups and all responses.

## Primary and diagnostic estimands

For each method, first average squared full-parameter error to L0 over the two replicas, then average questions within seed and seeds equally. Report (R_0) for MC6 and (R_m) for each (C_m).

For each (m\in\{0,1,2,5,11,23\}), estimate the within-support squared distance (W_m=E\|C_m-U_q\|^2), with (C_0=M\) denoting MC6. Report (W_m/W_0), the deviation from (1/(m+1)), absolute (W_m), and the total risk (R_m). Also report (B=E\|U_q-G_0\|^2) and the realized cross term in (R_m=B+W_m+2E\langle C_m-U_q,U_q-G_0\rangle). The equality is checked per question-replica using its stored joint Gram.

Use 5,000 paired bootstrap draws. Resample whole questions with replacement within each of the three frozen seed blocks, retaining every method and both replicas as a paired unit. Use PCG64 seed 20261224 and linear percentile 95% intervals. Report per-seed estimates, across-seed sample SD, pooled equal-seed estimates, valid counts, and exact resampling seed.

No equivalence margin is defined for the (1/(m+1)) profile. A confidence interval's overlap with the theoretical reference is descriptive and will not be called an equivalence test.

## Cost and numerical reporting

Report per-position payload, sampled and conditional draw counts, encoding time, decoding time, full-parameter backward time, Gram time, elapsed wall time, and allocated NPU memory. Separate the analytic count-profile calculation from measured full-parameter gradient reconstruction.

Keep the existing precision receipt separate. It covers one engineering prompt, 16 positions, and an NPU BF16 segmented-VJP versus CPU FP32/JAX comparison. Do not treat it as a 72-question absolute numerical error bound. The v0.5 observed residual ratio of 4.4802% exceeds the ideal reference 1/24. The new profile reports the measured deviation and does not assign its cause without evidence.

## Integrity and stopping gates

Every seed must contain all 24 original semantic IDs, bind to the v0.5 complete seal and original row hashes, reproduce the original prompt and sampler rows, retain the original MC6 and (U_q) messages, and reconstruct the original C23 packet exactly at (m=23). Each Gram must be finite and cover all 443 tensors and 14,768,307,200 parameters. Learner/sampler maximum probability difference remains at most (2\times10^{-6}). All 5,000 paired bootstrap draws and all three seed blocks must complete.

Stop the affected seed and retain its evidence on any seal mismatch, replay mismatch, incomplete coverage, nonfinite gradient/Gram, probability-gate failure, or resumed-boundary mismatch. Do not replace questions or draws, alter thresholds, or convert failed gates to a pass.

The computational result is COMPLETE only when all three seeds pass integrity gates and the paired analysis is generated from their seals. A scientifically inconclusive or discrepant (1/(m+1)) profile remains a reportable result, not a reason to change protocol.

## Outputs

- `protocol_freeze.md`
- `dispatch/execution_freeze.md`
- `implementation_audit.md`
- `run_manifest.json`
- one sealed per-seed directory with `identity.json`, `attempt_*.json`, `progress.json`, `group_*.json`, and `complete.json`
- `screening_results.csv`, `metrics.csv`, `bootstrap.csv`, `costs.csv`, and `report.md`
- `logs/` with hx task manifests and stdout/stderr
- `result_audit.md`

The implementation, execution freeze, and tests are stored alongside this protocol. The runner itself automatically writes `progress.json` after each group, `complete.json` after each seed, and the final CSV/report/manifest bundle after all three seeds. A task that remains in platform `RUNNING` without an updated progress receipt is considered operationally unresolved and must be inspected from its logs.
