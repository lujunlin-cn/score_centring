# GPT Result Audit · D22-C R1

**PASS · COMPLETE for R1.** Scope is a hypothetical clipped SGD step on
each archived 1.7B question separately at the corresponding A32 checkpoint.
The number of parameter updates performed in this analysis is zero.

## Independent checks

- Matched the execution freeze at `6e0bcb1` and all five source checksums in
  `run_manifest.json`. Checked normalized source text against Git and raw
  working-copy bytes against the manifest. All seven output checksums matched.
- Reopened the D-drive `exp002-v16-r16b-confirm-final.tar.gz`, SHA-256
  `f66e16af1af8527292a0837788249ce61b887b97587e747060df8304615556dc`.
  Used r4 for S1 and qwen4 for S2/S3. Verified all three completed summaries,
  archived identities, 144 distinct question IDs and split indices 761–904,
  144 trace and packet metadata digests against the v1.5 confirmation CSV,
  and all 4,032 wire payload sizes and digests. The 595,199 response tokens
  include 85 mixed groups and 59 constant-reward groups.
- Recomputed the 14 diagnostics independently of `r1.py`. For each packet
  and L0, constructed a 2D pair by Cholesky factorization of its two-by-two
  Gram, applied the loss coefficient −14/T, clipped each vector at norm 1
  with epsilon 1e−6, and directly formed the displacements at learning rate
  0.01. Constant groups were checked for zero Gram and blank angles. Compared
  all 576 packet rows, 288 group rows and eight seed or pooled metric rows
  with relative tolerance 5e−12 and absolute tolerance 2e−15. All passed.
- Reproduced PCG64(20261217) draws of shape (5000, 3, 48), replacing indexed
  operations with per-seed question multiplicities. The index SHA-256 was
  `58e2edd34dd7aca51a6912807c08bee21b22265e65ee6cb999a5a5b7e587d72f`.
  All 5,000 paired means, ratios and the two linear percentile endpoints
  matched. All denominators were valid.

## Verified findings

| Equal-seed mean | Six original draws | With 23 conditional redraws |
| --- | ---: | ---: |
| Squared gradient error | 51.448162 | 28.140454 |
| Squared displacement error | 9.467617e−6 | 5.528464e−6 |
| Direction cosine on defined groups | 0.919939 | 0.953328 |
| Absolute linearized loss change error | 0.009068 | 0.005280 |

The reduction in mean squared displacement error was **41.6066%**. The
paired 95% interval conditional on the three seeds was **38.9853% to
44.1246%**. Seed reductions were 41.6606%, 39.6356% and 43.9158%, with a
sample SD of 2.1412 percentage points. The ratio uses pooled mean errors.
The reported cosines give equal weight to the three seed means over 29, 30
and 26 defined groups respectively.

All 85 mixed groups favored conditional redraws after averaging the two
squared errors within each method. Five of 170 individual mixed-group packet
comparisons went in the opposite direction. The 59 constant groups yielded
ties with zero energy. All 340 candidate vectors on mixed groups and all 85
corresponding references exceeded the clipping threshold. Direction accounts
for nearly all measured displacement improvement.

## Unresolved issues and handoff

R1 establishes per-question geometry under stored full-parameter inner
products. The audit does not reconstruct the original NPU VJPs or measure
the realized FP32 optimizer drift. A true eight-group update also depends on
between-group products. R2 and R3 must establish the realized changes and
trajectory comparison from their own step and reload receipts. R4 supplies
cost evidence. Reserve accuracy, convergence and speed claims for the
corresponding direct measurements.
