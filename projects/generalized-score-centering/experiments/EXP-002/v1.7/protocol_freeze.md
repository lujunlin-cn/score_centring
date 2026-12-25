# EXP-002 v1.7 · D22-C

Human authorization is the recorded D21/D22-C decision and instruction to execute
R1–R4 on Harbin test, two 910B2s. This revision supersedes v1.6. It tests whether
a lower single-message error yields parameter updates and a four-update trajectory
closer to full-vocabulary score centering. Report adverse and null outcomes too.

## R1

Use the three sealed 48-row R16b sets selected by v1.5/verification/finalize_r16b.py.
Validate archive f66e16af1af8527292a0837788249ce61b887b97587e747060df8304615556dc,
seals, identities, trace and packet bindings and stats17. No group selection.
Within one group convert the confirmation Gram to the scale of mean token loss
by multiplying by (14 / valid_response_tokens)^2. For each replica independently
compute the unclipped gradient squared error, squared SGD displacement error,
cosine, absolute and relative norm errors and the L0 linearized loss change.
For method j and loss gradient g_j use d_j = -0.01 min(1,1/(||g_j||+1e-6)) g_j.
Linearization is g_0 dot d_j. Zero gradients have undefined angle and relative
error to zero is undefined. Include all zero energies. Average metrics over
replicas, then questions and equally across seeds. Report denominators. Compare
paired mean squared displacement errors by 1 minus ratio of means, with
5000 PCG64(20261217) within-seed paired group bootstraps and linear 95% intervals.
This is a per-group diagnostic at A32. No cross-group inner products are inferred.

## R2 and R3

Use v1.5 initial post-trained Qwen3-1.7B, the D template, original author_train
order and v1.0 train streams for seeds 2026121401/02/03. First 32 groups of
each frozen schedule, eight groups of eight responses per update. No filtering.
Fixed behavior, full distribution, temperature one, two lanes, first EOS included
or 1024 tokens. Preserve signed centered advantages 2(R-mean R), exact verifier,
and one global response-token denominator. Three independent FP32 masters and
SGD states, BF16 projection, all 1,720,574,976 parameters, eight causal backward
intervals accumulated in FP32, lr 0.01, clip 1, zero momentum and weight decay.
Each learner differentiates at its own current parameters. The loss is minus
advantage times (selected logit minus detached center dot logits).

L0 receives the normalized full q. MC6 and C23 share the six auxiliary labels
per token and transmit one 96-bit packet each. Use replica zero, v1.4 codec and
PCG64 domains, auxiliary key SHA256 of compact JSON
["D22-C/v1.7",seed,position,semantic_id,trace_q_sha256]. C23 uses 23 conditional
redraws. Decode from bytes. Share immutable prompts, sampled actions, masks, q,
rewards and advantages across all three arms, preserving per-group hashes.
R2 is update one for all seeds. Require finite nonzero gradients and actual
displacements for each arm, common initial state, full coverage, verified reload
and matching receipts before R3 updates two through four. Preserve every step
and resume only from an intact consecutive sealed prefix. Constant groups
contribute zero with all tokens counted. Stop on missing signal at R2, all-zero
seed rewards, nonfinite quantities, corrupted seals, mismatched streams,
model, data, packets, alignment, update or restoration failure.

Compare preclip gradients, realized FP32 update errors, direction and norm,
and squared FP32 distance to the independently evolving L0 trajectory at each
step. Primary descriptive contrast is 1 minus ratio of mean squared distances
at update four, with per-seed values and sample SD. A positive contrast and
at least two positive seeds count as directional support. Report discrepancies.
Three seeds support descriptive inference only. Common training rewards describe
the sampler. For behavior comparisons generate separately from each projected
learner on the same first four validation.jsonl prompts (source author_reward) at steps one and four
using v1.0 eval streams. Report accuracy over 32 responses per arm, seed and
endpoint. Exclude these prompts from optimization. No convergence claim.

## R4

Measure synchronized elapsed times, shared rollout and six draws, conditional
sampling, per-arm packet encoding and decoding, actual host/device transfers,
forward, backward, optimizer, checkpoint, peak allocated HBM, wire payload and
whole-step wall time. This is single-host communication. Record logical message
bytes separately from dense device transfers. Report total matched execution
wall time and attributed serial costs per arm with common stages each charged
once. Compare squared update error reduction per additional attributed second
only when incremental cost is positive. Persist immutable progress and failures.
No 14B parameter updates are part of this protocol.
