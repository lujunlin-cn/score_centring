# EXP-003 v0.3 implementation audit

Status: `OPEN_TEST_GATE`

The 14B rehearsal sources were extended into `code/long14.py`. The formal
runner keeps the verified four-stage VJP and accelerated graph path, binds each
update to the frozen `author_train` schedule, uses the ordinary Score A arm,
normalizes by the global valid-response-token count, applies stateless SGD to
CPU FP32 masters, and projects the next update from an immutable checkpoint.

The checkpoint transaction writes four stage files (`A_000.pt` through
`A_003.pt`) with a binding receipt, parameter count, optimizer state and file
hashes. The formal runner now uses `state14.save_checkpoint` and
`state14.load_checkpoint`, carries the native 32-stream sampler receipt into
the binding, keeps FP32 masters in memory between milestones, and restores the
latest sealed milestone in a fresh process. Uncheckpointed step directories
are moved to `recovery/` before a resumed run so they cannot silently provide
learner state.

Local implementation tests pass `24/24` and Python compilation succeeds. The
two-card gate must still verify one real update, finite non-zero gradients,
non-zero BF16 displacement, full-vocabulary probability parity, strict
checkpoint seal, and fresh-process replay. No formal platform task may be
submitted until that live gate receipt is archived.
