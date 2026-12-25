# Independent implementation audit · EXP-002 v1.7

GPT review of D22-C against `protocol_freeze.md` and the frozen v1.5 inputs.
The reviewer inspected local source and used temporary CPU fixtures. Hardware
receipts and scientific results require separate checks.

## R1 · PASS at 6e0bcb1

The SHA-256 pin of the local confirmation bundle matches the protocol.
`code/r1.py` selects the r4 S1 and qwen4 S2/S3 roots in
`../v1.5/verification/finalize_r16b.py`. The three A32 identities, question
order, completion digests, token and row alignment, wire sizes and hashes are
checked before `stats17._collect` validates the twelve-column Grams.

The conversion from centered binary reward divided by seven to twice centered
reward divided by the group token count multiplies the Gram by (14/T)^2.
Changing the sign of both score vectors to loss gradients preserves these
products. Clipping each vector separately before forming squared displacement
error and then averaging the two errors targets a single packet. The code
retains constant groups in energy means and counts defined directions
separately. Each resample retains the whole paired question within its seed.
The four regression tests in `code/test_r1.py` passed under Python 3.11.

## R2–R4 · PASS for implementation at 466c30b

The first review of 6e0bcb1 identified reuse of reload markers without
rehashing the sealed prefix, a non-atomic CSV write, an incomplete input12
dependency and Windows locale-dependent decoding of the Git root. Commit
466c30b repairs these paths. Independent checks included the following.

- Two default Python 3.11 builds matched SHA-256
  `e3555af87cd766410a5f6f4bdcb8558c0ac4be2ad2277c5ca5247ca47f632dc7`.
  All bundled Python sources compiled. The runtime also needs the specified
  gsc11 release whose normalized source digest is checked at entry.
- For 15 permuted positions at each vocabulary size 63 and 151936, both
  packet streams matched v1.4 `wires14.encode_block` replica zero byte for
  byte. Decoded FP32 estimates matched `gradient_c23.decode_estimate`;
  inactive rows were zero. The original six labels are shared. The two
  candidate decoders use only the message and public layout.
- The fixed sampler, initial weight check, pinned schedule, global response
  denominator, zero-advantage handling, and analytical centered loss follow
  the protocol. The learner reuses one device allocation and projects each
  arm's independent FP32 master before differentiating. The eight backward
  intervals preserve causal history. Geometry uses full aligned tensors.
  A two-tensor CPU fixture returned the expected norms, angle and distance.
  Separate evaluations project the updated arms after the training batch.
- An intact restart fixture passed. Changing the recorded step, corrupting a
  checkpoint or skipping a step each caused rejection. A three-seed,
  four-step summary fixture recovered the known ratio of means, two positive
  seeds and identical CSV bytes after a second invocation.
- The measured learner transfers cover dense batch inputs and accumulated
  gradient returns. Sampler offload is inside rollout time, and parameter
  projection is inside optimizer time. Twelve bytes refers to the logical
  message. Attributed serial time includes shared stages once per hypothetical
  arm. Checkpoint-inclusive timing is also emitted. The actual joint step
  time occurs once per step even though it appears on all three CSV rows.
  Report initialization, evaluation, reload and whole-job elapsed time
  separately. Fixed arm order leaves timing sensitive to warm-up and load.

Before formal dispatch retain a successful three-arm engineering step and
fresh-process restore on the target device, then record the actual commit,
bundle hash, commands, environment and seeds. The earlier five-direction VJP
only exercises the older diagnostic path. The result review should verify
all three R2 reloads before R3, all twelve step seals and independent endpoint
evaluations. Report the four-step distances as a descriptive trajectory result
conditional on these three seeds.
