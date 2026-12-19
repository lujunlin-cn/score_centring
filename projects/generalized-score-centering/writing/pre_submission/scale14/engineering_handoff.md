# EXP-003 14B engineering handoff

Status: DRAFT_FOR_REVIEW. The handoff is for Human and GPT approval. It does not authorize platform access, dispatch, or a new experiment.

## Proposed topology

Use two independent containers with four Ascend 910B2 cards each.

- Container S holds the frozen 14B behavior model and sampler on four cards. It emits the shared eight-response groups and persists the trace, probabilities, rewards, normalized rows, packet replicas, and RNG receipts.
- Container L holds one learner arm on four cards. It uses the existing four causal stages (0,9), (9,20), (20,31), and (31,40) from model_layout.py, with one stage per card. The two containers exchange only the explicitly frozen rollout and gradient payloads through the approved transport.
- A coordinator binds one seed, one model revision, one question schedule, one trace digest, one execution digest, and one output root. The next seed starts only after the previous seed has passed replay, diagnostic checks, archive verification, and close.

The topology is a proposed mapping. It requires a real 2x4 inventory, HCCL/host transport probe, stage memory measurement, and a fresh implementation audit before a freeze. Existing paired14.py and chain14.py are two-card engineering probes and do not implement this 2x4 fixed-track experiment.

## Proposed fixed-track work

For each seed, generate the 24 assigned questions in source order. Use eight responses per group, the same Qwen3 prompt, enable_thinking=False, temperature 1, full vocabulary, EOS-inclusive 1024-token cap, AST/Fraction scoring, shared behavior trace, and zero learner updates during confirmation.

The 12 full-parameter directions retain the v1.5 order and accounting:

L0, MC6.0, MC6.1, Ptail.0, Ptail.1, C23.0, C23.1, TOP32.0, DMC6.0, DMC6.1, DC23.0, DC23.1.

DMC6 and DC23 subtract L0 at the logit-side before the same full-parameter VJP. Every group stores a 12x12 FP64 Gram with labels, parameter-layout digest, question identity, trace digest, path identifier, and costs. Constant-reward groups remain exact zero vectors and stay in the receipt set.

The statistical shape may reuse the v1.5 analysis implementation after it is parameterized for 24 groups per seed. This is an implementation requirement for the future audit, not a new scientific threshold. Existing v1.5 decision rules must be copied into a new approved protocol and adapted only for the approved row count.

## Storage accounting

All values below are decimal bytes from the local planning calculation. They are estimates and exclude platform-specific temporary allocations.

| Item | Bytes | Approx. GB |
|---|---:|---:|
| Pinned model files | 29,552,584,193 | 29.55 |
| One 14B FP32 master | 59,073,228,800 | 59.07 |
| One serialized A or B checkpoint, with 1% overhead | 59,663,961,088 | 59.66 |
| Three A32 checkpoints | 178,991,883,264 | 178.99 |
| Initial model + 80 GB data/logs + 100 GB reserve + three A32 | 388,544,467,457 | 388.54 |
| A16/A32 archive for three seeds | 354,439,372,800 | 354.44 |
| Twelve full FP32 direction vectors | 708,878,745,600 | 708.88 |
| Largest stage's twelve vectors | 180,034,547,712 | 180.03 |
| One 12x12 FP64 Gram | 1,152 | 0.000001 |

Writing every 12-vector set at once would put the confirmation base near 1,097.42 GB. The engineering design should stream one stage or parameter shard, reduce its 12x12 FP64 Gram, release the direction buffers, and retain only the small Gram and receipts. The corresponding planning estimate is about 568.58 GB when the largest stage buffer is added to the three-A32 base.

For 72 confirmation questions, a worst-case 8x1024x151,936 FP32 probability block is 4,978,638,848 bytes per group. Keeping all 72 groups resident would require about 358.46 GB. The sampler must process one group at a time. The two randomized packet replicas and TOP32 payloads for all 72 questions are only about 193.46 MB under the v1.5 byte accounting.

The storage helper in preflight.json also reports two training policies. Sequential seed archival with release estimates 567.54 GB including the model, data/logs, reserve, and six live checkpoint writes. Keeping all recent checkpoints estimates 806.19 GB. These estimates do not authorize a run.

## Time and stop conditions

Use the existing engineering cost variables without introducing a new scientific threshold.

- t_u is the measured seconds for one paired training step, including sampling, update, checkpoint commit, and local verification.
- t_g is the measured seconds for one fixed-track question's complete 12-direction Gram diagnostic, including both numerical paths and receipt writes.
- For three 32-step seeds and 72 confirmation questions, the computational estimate is 96*t_u + 72*t_g, plus model load, container synchronization, archive transfer, and independent replay. The old v1.2 bound of 252,000 seconds is a historical planning reference and must be reapproved if reused.

Stop before dispatch on any missing model or tokenizer pin, topology mismatch, insufficient disk, stage or parameter-layout mismatch, HCCL/transport failure, probability drift, checkpoint mismatch, missing row, nonfinite value, invalid Gram, replay mismatch, or unverified archive. A partial run remains PARTIAL.

## Required future handoff

Before a new freeze, GPT and Human need an implementation audit covering the real 2x4 launch, Qwen3-14B inventory, stage placement, A32 persistence, shard-streamed Gram, packet accounting, recovery, and archive closure. The current directory contains planning artifacts only.

