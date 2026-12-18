# v1.3 implementation audit follow-up

After the independent audit in `implementation_audit_external.md`, Codex made two bounded corrections.

- `_law` now computes conditional weights in log-space with `lgamma`, reducing finite-precision underflow for extreme observed probabilities.
- `derive_key()` binds auxiliary streams to semantic ID, seed, phase and group. The call-site still has to use this helper for every scientific row.
- Added explicit winner/conditional domain separation and extreme-law tests.
- Added synthetic `stats13` contract coverage for complete rows, bootstrap metadata and delete-one sensitivity.

Local regression is 14/14. The remote regression is 14/14 with 1,000 stress cases. These corrections do not change the frozen mathematical target or create a formal result.

Remaining blockers are unchanged. `input13` has no reviewed manifest, `worker13` and `measure13` are not wired to the real learner, a new release and execution freeze are absent, and no 24-group full-parameter run or 5,000-row real bootstrap exists.
