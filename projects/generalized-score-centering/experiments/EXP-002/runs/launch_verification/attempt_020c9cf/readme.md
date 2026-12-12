# EXP-002 formal restart

The detached chain started `RUN-001 / 0.8B / 2026121102` on December 11, 2026 at 09:39:35 China Standard Time. The invoked code is `020c9cf431a32c630969ffc90be8901b6ace552b`. The deployment archive had SHA-256 `6e1c740a618907d24018364f03a53b888eb1a67d237e9fe98946da2beb03c62d`. Windows archive line endings were normalized to LF and the result was verified against the committed source hash manifest before launch.

Both Base models passed the full-length sampler regression, maximum-length learner test and full AdamW restoration. The maximum probability row-sum errors on the first frozen group were `7.152557373046875e-7` for 0.8B and `5.9604644775390625e-7` for 2B. Both shared-zero diagnostic probes returned exactly zero same-path policy probability difference. The first formal 0.8B rollout group replayed the smoke group's prompt, response and sampler weight hashes exactly.

The first formal step processed 64 responses in 604.02 seconds. All rewards and both gradient norms were zero, and neither learner's weights changed. The second step began. This directory records launch verification only. The server retains the live execution and checkpoint state.

- Run workspace `/root/work/filestorage/hajimi2026/workspaces/exp002-v0.2-retry.J7rPehTs`
- Checkpoints `/root/work/filestorage/hajimi2026/ckpt/exp002-v0.2-retry.J7rPehTs`
- Live status `results/chain.status` under the run workspace
- Initial launcher PID `12793`

Filestorage reported 60.81 GiB available before the formal run. Based on measured optimizer checkpoints and the maximum pre-final uncompressed sampled probability payload, the projected late-run storage peak is about 60.44 GiB plus logs and metadata. The run compresses the probability archives losslessly. Monitor the actual storage use before the final 2B checkpoint.

## Stopped run

The server recorded `PARTIAL` at 10:39:38 China Standard Time on December 11, 2026. The first 0.8B seed completed 5 of 64 scheduled steps and collected 6 of 8 groups for step 6. All 368 responses in 46 groups received zero reward. Both arms recorded zero changes to the master and BF16 weights. The run stopped before the lag-16 and lag-64 measurements. [Outcome](stopped/outcome.json) · [Update log](stopped/updates.jsonl) · [Rollouts](stopped/training_rollouts.jsonl)
