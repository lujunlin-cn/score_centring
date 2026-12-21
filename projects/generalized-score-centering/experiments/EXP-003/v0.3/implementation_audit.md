# EXP-003 v0.3 implementation audit

Status: `OPEN_TEST_GATE`

The 14B rehearsal sources were extended into `code/long14.py`. The formal
runner keeps the verified four-stage VJP and accelerated graph path, binds each
update to the frozen `author_train` schedule, uses the ordinary Score A arm,
normalizes by the global valid-response-token count, applies stateless SGD to
CPU FP32 masters, and projects the next update from an immutable checkpoint.

The checkpoint transaction writes four stage files (`A_000.pt` through
`A_003.pt`) with a binding receipt, parameter count, optimizer state and file
hashes. The next update refuses to start when the previous checkpoint receipt
is missing. Existing completed steps are skipped only when their immutable
`complete.json` is present.

The two-card gate must still verify one real update, finite non-zero gradients,
non-zero BF16 displacement, full-vocabulary probability parity, checkpoint
seal, and fresh-process reload. The current code has passed local compilation,
but no scientific run is accepted until the live gate receipt is archived.
