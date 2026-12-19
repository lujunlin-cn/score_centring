# Figure and table manifest

## Existing reusable figures

- `experiments/EXP-001/runs/RUN-001/figures/p5_objectives.svg` — finite-dimensional local-vs-full objective reversal.
- `experiments/EXP-002/v1.1/runs/RUN-002/figures/primary.svg` — H3 primary effect.
- `experiments/EXP-002/v1.1/runs/RUN-002/figures/strata.svg` — stratified contribution diagnostics.
- `experiments/EXP-002/v1.1/runs/RUN-002/figures/calibration.svg` — calibration comparison.
- `experiments/EXP-002/v1.1/runs/RUN-002/figures/cost.svg` — computational cost comparison.

## Required paper figures

1. **Interface diagram** showing sampled-label access, fixed reversible message, decoder and full-parameter VJP. Source: `theory/interface_definition.md`.
2. **Capacity curve** showing the 95/96-bit frozen-channel certificate and the explicit assumptions. Generate from `theory/packet_boundary.py` without hardcoding values.
3. **Risk decomposition** showing `M-G`, `C-G`, `M-C` and the Gram cross term for the audited 0.6B fixed-track run.
4. **Scale replication forest plot** for 0.6B, conditional 1.7B and later 14B, with seed estimates and bootstrap intervals. Do not render a point for pending runs.
5. **Cost-risk frontier** with calls, bytes, time and MSE for L0, Ptail, MC6, C23 and DC23.

## Tables

- `claim_evidence_matrix.csv` is the source for the claims table.
- `experimental_evidence.md` is the source for the audited 0.6B numerical table.
- A 1.7B/14B row may be added only from sealed `metrics.csv` and independent audit output.
