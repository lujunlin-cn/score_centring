# Experimental evidence before paper writing

## Evidence hierarchy

### Tier A: independently audited

- EXP-001 finite-dimensional exact enumeration is complete.
- EXP-002 v1.4 RUN-003 fixed Qwen3-0.6B evidence is independently audited. C23 vs MC6 equal-group MSE reduction is 30.0944%, with paired bootstrap interval 24.3003%–37.2395%.
- TASK-055 exact certificates, general grid regression and the two independent theory reviews pass with scope restrictions.

### Tier B: conditional on the user-specified assumption

The user asked us to assume that the three R16 1.7B seeds pass all pre-set gates. Under that assumption, the paper package may reserve a cross-model confirmation row. The row must remain marked `ASSUMED_PENDING_RESULT_AUDIT` until the actual `complete.json`, update receipts, checkpoint receipts, confirmation rows and independent GPT audit are present.

The required R16 evidence bundle is:

- three seed `complete.json` files
- `update_01.json` and recovery `replay_step_01.json` for every seed
- checkpoints 08, 16, 24 and 32
- all group, q-probability, reward, advantage and denominator receipts
- finite gradient/update measurements
- complete 12-label confirmation rows with two numerical paths
- 5,000-draw PCG64 bootstrap with at least 4,750 valid draws
- `result_audit.md` produced independently from the raw bundle

### Tier C: planned

- 14B fixed-track replication under the protocol in `14b_execution_protocol.md`.
- Any matched multi-step SC/A training comparison. This is a separate experiment and cannot be silently folded into the current fixed-track theory paper.

## Current quantitative anchors

| Quantity | Value | Interpretation |
|---|---:|---|
| 0.6B C23 vs MC6 reduction | 30.0944% | fixed-track descriptive result |
| 0.6B paired bootstrap interval | 24.3003% to 37.2395% | conditional on three archived training tracks |
| 0.6B MC6 vs Ptail reduction | 66.8515% | method comparison with task/support dependence |
| 0.6B per-seed C23 reduction | 33.2726%, 24.6618%, 30.6265% | all three positive in RUN-003 |
| v1.1 B32 minus A32 pass@1 | +0.52 percentage points | interval crossed zero |
| v1.1 H3 direction | 0/3 reversals | pre-registered reversal not met |
| v1.1 H4 improvement over U | 0/3 seeds | no training-benefit evidence |
| C23 conditional-count reduction | 23/24 | theorem component only |

## Reporting rule

Use the values above only with their scope labels. If an R16 or 14B statistic is not in a sealed raw receipt and independent audit, leave the corresponding table cell as pending rather than interpolating or copying a smoke result.
