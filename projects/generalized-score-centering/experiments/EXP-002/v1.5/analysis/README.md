# v1.5 fixed-trajectory analysis

`stats17.py` validates sealed group receipts and computes per-seed risks, Gram
cross-term identities, payload and call costs, deletion sensitivity, worst-five
groups, and the frozen 5,000-draw PCG64 bootstrap.

Run it with a new output directory.

```text
python analysis/analyze.py --input confirmation_rows.jsonl --output analysis/confirmation
```

The input must contain complete `confirmation` rows for all 48 groups of each
seed. Each row must include the twelve frozen labels and a 12 by 12 full
parameter Gram matrix.

The analyzer refuses an existing output directory, duplicate identities,
missing methods, invalid costs, non-finite Gram values, all-zero confirmation
seeds, and incomplete numerical receipts. Incomplete coverage is reported as
`PARTIAL` and does not run bootstrap inference.

The `primary.decision` field is `PASS_PRIMARY` only when the frozen criteria
are met. Otherwise it is `UNRESOLVED` with explicit reasons.
