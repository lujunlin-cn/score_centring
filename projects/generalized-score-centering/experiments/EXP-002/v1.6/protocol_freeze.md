# EXP-002 v1.6 · D22-C R1–R4 paired-update supplement

This experiment records the engineering and statistical supplement selected in
D22-C. It is independent of EXP-002 v1.5 and does not overwrite any prior
receipt.

## Scope

- R1 uses archived 1.7B full-parameter 12×12 Gram receipts to compute SGD
  update error, cosine similarity, update norm error, and first-order local
  loss change for MC6 and C23.
- R2 and R3 use an exact Gram-geometry representation of the archived full
  parameter gradients. The representation preserves every inner product in a
  group Gram, but it does not claim to be a new full-model VJP run. R2 is one
  paired update per seed. R3 is a four-update short trajectory per seed.
- R4 reports measured sampling, serialization, Gram, conditional-resampling,
  wire, audit and effective-cost quantities from the same sealed receipts.

The Gram-geometry designation is intentional. A full-model paired VJP run
would require new model-side gradient receipts and remains a follow-up
experiment. These results can support the restricted claim that the observed
risk ordering transfers to SGD geometry under the archived gradients.

## Frozen settings

- Model identity: Qwen3-1.7B, EXP-002/v1.5 R16b confirmation receipts.
- Seeds: 2026121401, 2026121402, 2026121403.
- Optimizer: SGD, learning rate 0.01, momentum 0, weight decay 0.
- Group coefficients and token normalization are those sealed in each receipt.
- MC6 and C23 share each archived group, reward vector and coefficients.
- R2 uses the first eight mixed groups available for each seed.
- R3 uses the first four blocks of eight mixed groups available for each seed.
- R4 keeps the original measured wall-clock and payload fields.

## Stop criteria

Any malformed Gram, non-finite quantity, non-positive reference energy, broken
paired identity, or mismatch between the raw receipt and the derived record
stops the affected stage. No threshold is relaxed.
