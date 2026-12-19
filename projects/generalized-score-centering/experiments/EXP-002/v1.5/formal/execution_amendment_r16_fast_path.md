# EXP-002 v1.5 R16 execution amendment

## Reason

The stopped R15 tasks entered the old kv_replay.accumulate_prefix path. The
R15 release contained the audited fast_learner.py, but r5.py did not call it.
This caused the formal learner to use the slow per-token replay path.

## Engineering change

R16 wires the existing, previously checked 1.7B implementation into the formal
runner.

- call prepare_buckets once after constructing the learner
- use fast_learner.replay(..., tail=True, vector_b=True) for each width-two
  micro-batch
- retain objective.backward_fp32 for the same eight-way FP32 accumulation
- keep the sampler, q receipts, rewards, advantages, token normalization,
  SGD settings, checkpoint protocol, recovery checks, seed schedule and stop
  criteria unchanged

The new release is written to a unique directory and does not overwrite R15.
The formal protocol remains EXP-002/v1.5. R16 identifies the implementation
revision only.

## Required validation before resubmission

1. compile and receipt checks on the new release
2. one real NPU seed smoke update with the R16 path
3. nonzero full-parameter gradient and finite update checks
4. group and probability receipts unchanged from the R15 frozen sampler
5. only after the smoke update passes, submit the three independent seeds
