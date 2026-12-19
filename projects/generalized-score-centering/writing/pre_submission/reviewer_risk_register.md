# Reviewer risk register

| Risk | Why a reviewer may raise it | Mitigation already prepared | Remaining action |
|---|---|---|---|
| Conditioning/Rao--Blackwell is known | Existing sampling literature contains conditional-count estimators | `literature_notes/restricted-recovery/literature_review.md` and `literature_notes/novelty_audit.md` | State novelty as a joint boundary under a precise restricted interface |
| 96-bit result is overclaimed | Capacity depends on the code, decoder and side information | `theory_statement.md`, `packet_boundary_formal.md` | Put channel assumptions in theorem statement and appendix |
| C23 is presented as full variance reduction | `23/24` only applies to conditional-count residual | `independent_review_gram.md` | Repeat the restricted wording in abstract, theorem and captions |
| Gram matrix is treated as full risk identification | Unobserved gradient directions are absent | `independent_review_gram.md` | Report partial identification and Moore--Penrose lower bound |
| 0.6B result is overgeneralized | One fixed snapshot and 24 groups | `experimental_evidence.md` | Use 1.7B and 14B as independent fixed-track replications |
| 1.7B is mistaken for a SC training comparison | v1.5 formal arm is ordinary-score A only | `protocol_freeze.md` and `experimental_evidence.md` | Label it snapshot generation and confirmation only |
| Finite precision is hidden | FP64 Gram arithmetic is not exact real-valued backprop | `finite_precision_bound.md` | Include numerical receipts and separate them from theorem claims |
| Baseline fairness is unclear | Ptail, MC6, C23 and L0 have different calls/bytes | `analysis/README.md` and `stats17.py` | Include a cost table with calls, bytes and time per replica |
| Platform recovery invalidates provenance | R15 and R16 had launcher failures | `r15_submission_postmortem.md`, `execution_amendment_r16_fast_path.md` | Include every retry and sealed checkpoint in the appendix |
| Novelty overlap with sparse distillation/control variates | Direct neighboring methods exist | literature cards and comparison matrix | Add a line-by-line related-work table before submission |
| No matched multi-step learning evidence | Fixed-track risk is not training reward | v1.1 audit explicitly limits claim | Treat learning benefit as future work or run a separately frozen experiment |
| Anonymous reproducibility failure | CLI and private paths may leak identifiers | `submission_checklist.md` and manifest script | Build an anonymized artifact bundle and test from a clean checkout |
