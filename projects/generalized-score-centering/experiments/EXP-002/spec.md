# EXP-002 Specification v0.1
# Qwen3.5 Empirical Score-Covariance Diagnostics under TIM

**Status:** DRAFT_FOR_HUMAN_APPROVAL  
**Owner:** GPT (Experiment Design) + Codex (Implementation)  
**Hardware:** 2 × Huawei Ascend 910B2  
**Primary model:** Qwen3.5-0.8B-Base  
**Replication model:** Qwen3.5-2B-Base  
**Primary task:** Countdown  
**Experiment type:** Mechanism validation + controlled RL pilot

## 1. Research Questions

RQ1. Does the full-parameter Score Function exhibit material cross-token covariance under real Qwen3.5 rollouts?

RQ2. Does minimizing the token-local second-moment objective differ from minimizing the full sequence gradient variance?

RQ3. Does Policy Lag change the magnitude and structure of cross-token covariance?

RQ4. Do these statistical observations replicate across Qwen3.5-0.8B and Qwen3.5-2B?

## 2. Research Hypotheses

- H1: Under nonzero TIM, the raw conditional expected Score is nonzero. Exact Score Centering removes this conditional mean.
- H2: The cross-token contribution to full-parameter gradient energy is not universally negligible.
- H3: The local second-moment optimum and full-gradient variance optimum can differ on real Qwen3.5 trajectories.
- H4: At least part of the observed statistical structure replicates at 2B scale.

H1–H4 are empirical hypotheses. No positive result is assumed.

## 3. Models and Hardware

### 3.1 Models

Primary:
`Qwen/Qwen3.5-0.8B-Base`

Replication:
`Qwen/Qwen3.5-2B-Base`

Use official Base checkpoints. Use text-only input. Include every parameter participating in the text-generation computation.

Do not use LoRA, quantization or parameter freezing in the primary experiment.

### 3.2 Device allocation

Preferred allocation:

- NPU 0: frozen Sampler Policy q.
- NPU 1: Learner Policy pθ, backward and optimizer updates.

Record actual HBM capacity, interconnect, CANN, driver, torch_npu and framework versions.

### 3.3 Hardware gate

Before training, verify:

1. Both 910B2 devices are visible.
2. Both models load successfully.
3. Qwen3.5 Gated DeltaNet and Attention execute correctly.
4. Full-vocabulary logits are available.
5. Backward propagation produces finite gradients.
6. AdamW completes an optimizer update.
7. A checkpoint can be saved and reloaded.
8. Both devices can exchange the required probability tensors.

Use BF16 weights and FP32 probability normalization and gradient-statistic accumulation.

If full-parameter training is unsupported, stop and report BLOCKED. Do not silently replace it with LoRA or Logit-Space measurements.

## 4. Dataset and Evaluation

### 4.1 Countdown

Use Reasoning Gym.

Generate and freeze:

- 20,000 training prompts.
- 1,000 validation prompts.
- 1,000 independent test prompts.

Use a fixed generation seed and a pinned Reasoning Gym commit.

Create a deterministic 9,000-prompt subset for comparison with VCPO.

Reserve 64 fixed test prompts for periodic evaluation.

Reward:

- Correct verified answer: +1.
- Incorrect or invalid answer: 0.

### 4.2 Optional secondary task

After the Countdown primary experiment passes, prepare GSM8K using the official train and test splits.

Do not use GSM8K results to replace a failed Countdown experiment.

## 5. Rollout Configuration

| Parameter | Value |
|---|---|
| Temperature | 1.0 |
| Top-p | 1.0 |
| Top-k | Disabled |
| Repetition penalty | 1.0 |
| Max prompt tokens | 512 |
| Max response tokens | 1,024 |
| Completions per prompt | 8 |
| Training prompts per update | 8 |
| Reward | Binary exact match |

Use the official Qwen3.5 chat template. Freeze the template and serialized prompt hash.

No logit filtering is permitted in the primary experiment.

## 6. Training-Inference Mismatch

Define Policy Lag R as the number of Learner updates since the Sampler checkpoint.

Diagnostic checkpoints:

- R = 0: On-policy reference.
- R = 16: Moderate Policy Lag.
- R = 64: High Policy Lag.

For R = 16 and R = 64, keep q frozen while pθ updates.

Use the same model implementation and precision for q and pθ. This isolates policy lag from numerical engine discrepancy.

Do not inject synthetic weight noise in the primary experiment.

## 7. Training Pilot

Train Qwen3.5-0.8B-Base using two methods:

A. GRPO with group-centered rewards, without SC.

B. The same GRPO objective with exact Score Centering.

Shared settings:

- Group size: 8.
- Prompts per update: 8.
- Responses per update: 64.
- Training updates: 64.
- Optimizer: AdamW.
- Learning rate: 1e-6.
- Weight decay: 0.
- Gradient clipping: 1.0.
- KL coefficient: 0.
- Entropy coefficient: 0.
- Reward standardization: Disabled.
- Random seeds: 3.

For SC, use the exact behavior-policy conditional center.

The loss must implement:

\[
L_{\mathrm{SC}}=
-\frac1N\sum_i A_i
\sum_t
\left[
\log p_\theta(y_{i,t}|h_{i,t})
-
\sum_v q(v|h_{i,t})
\log p_\theta(v|h_{i,t})
\right].
\]

Treat q probabilities as detached constants during differentiation.

Use identical data, reward functions and optimizer settings across paired methods.

Save checkpoints at updates 0, 16 and 64.

## 8. Full-Parameter Gradient Diagnostics

For each frozen evaluation trajectory i, define:

\[
x_{i,t}=
\nabla_\theta\log p_\theta(y_{i,t}|h_{i,t})
-
\sum_v q(v|h_{i,t})
\nabla_\theta\log p_\theta(v|h_{i,t}).
\]

Compute the exact full sequence gradient:

\[
S_i=\sum_t x_{i,t}.
\]

Implementation requirement:

Compute S_i through one backward pass over the sequence-level centered log-probability objective.

Do not approximate S_i using a sum of independently measured logit norms.

For each trajectory, record:

\[
E_i^{\mathrm{full}}=\|S_i\|_2^2.
\]

For token-local energy, use two measurement levels:

**Level 1: All-token Logit-Space Proxy**

\[
\delta_{i,t}^{SC}=e_{y_{i,t}}-q_{i,t}.
\]

Compute:

\[
E_i^{\mathrm{logit}}
=
\sum_t\|\delta_{i,t}^{SC}\|_2^2.
\]

This is a Logit-Space statistic, not a full parameter-gradient norm.

**Level 2: Full-Parameter Token Gradient**

For selected trajectories, calculate:

\[
\|x_{i,t}\|_2^2
\]

using the complete trainable text-model parameter set.

Sample four token positions per response, stratified across four equal relative-position bins.

Use the Horvitz–Thompson inclusion weights to estimate:

\[
E_i^{\mathrm{local}}
=
\sum_t\|x_{i,t}\|_2^2.
\]

Keep the sampled-position estimate separate from the all-token Logit-Space Proxy.

## 9. Cross-Token Measurements

For every trajectory, calculate:

\[
\widehat C_i^{cross}
=
E_i^{full}-\widehat E_i^{local}.
\]

This estimates:

\[
2\sum_{t<u}x_{i,t}^{\top}x_{i,u}.
\]

Report:

1. Signed cross-token contribution.
2. Absolute cross-token contribution.
3. Cross-token contribution divided by local energy.
4. Dependence on response length.
5. Dependence on Policy Lag.
6. Dependence on Reward.

Do not conclude that cross-token covariance is zero because its signed average is near zero. Report the absolute contribution and its distribution as well.

## 10. Local Versus Full Variance Optimization

Use a fixed scalar Reward Baseline B for this diagnostic only.

Define:

\[
G_i(B)=(R_i-B)S_i.
\]

Local objective:

\[
L_{\mathrm{local}}(B)
=
E[(R_i-B)^2E_i^{\mathrm{local}}].
\]

Full-gradient variance:

\[
V_{\mathrm{full}}(B)
=
E[\|G_i(B)-E[G_i(B)]\|_2^2].
\]

Estimate:

\[
B_{\mathrm{local}}^*
=
\arg\min_B L_{\mathrm{local}}(B)
\]

and:

\[
B_{\mathrm{full}}^*
=
\arg\min_B V_{\mathrm{full}}(B).
\]

Use a calibration/evaluation split at the prompt-group level:

- Calibration prompts: 50%.
- Evaluation prompts: 50%.

Estimate both baselines on calibration prompts. Evaluate their objective values on independent evaluation prompts.

Also report the ordinary Reward Mean baseline.

Do not use the offline oracle baselines as training methods.

## 11. Sample Sizes

### Qwen3.5-0.8B

- 3 seeds.
- R = 0, 16, 64.
- 32 prompt groups per condition.
- 8 completions per prompt.
- 256 trajectories per seed-condition.
- Full sequence gradient measured for all trajectories.
- Full-parameter token-gradient diagnostics on 8 prompt groups per condition.
- Four stratified token positions per selected trajectory.

### Qwen3.5-2B

Run only after the 0.8B experiment passes its hardware and implementation gates.

- 3 seeds.
- R = 0, 64.
- 16 prompt groups per condition.
- 8 completions per prompt.
- 128 trajectories per seed-condition.
- Full sequence gradient measured for all trajectories.
- Full-parameter token-gradient diagnostics on 4 prompt groups per condition.
- Four stratified token positions per selected trajectory.

If the planned sample sizes cannot be completed, report PARTIAL. Do not silently lower them.

## 12. Primary Metrics

| Metric | Purpose |
|---|---|
| Conditional Score Mean | Measure raw TIM drift |
| Centered Score Residual | Verify SC implementation |
| Token Local Energy | Local second-moment objective |
| Full Sequence Gradient Energy | Full parameter gradient magnitude |
| Cross-Token Contribution | Measure non-additivity |
| B_local* | Local objective optimum |
| B_full* | Full gradient variance optimum |
| Held-out Variance Gap | Evaluate local/full optimum disagreement |
| Mean KL(q||p) | Quantify Policy Mismatch |
| Mean Absolute Log-Ratio | Quantify probability discrepancy |
| Reward / Accuracy | Learning outcome |
| Gradient Norm | Update stability |
| Collapse Events | Training reliability |

## 13. Statistical Analysis

- Aggregate results by prompt group.
- Use 1,000 prompt-cluster bootstrap resamples.
- Report mean, sample standard deviation and 95% confidence intervals.
- Report results separately for each seed.
- Do not treat responses from the same prompt as independent observations.
- Compare paired seeds and identical prompts wherever possible.

## 14. Decision Criteria

### Mechanism supported

The empirical cross-token hypothesis receives support if:

- The full-parameter cross-token contribution is materially nonzero.
- Its 95% confidence interval excludes zero, or its absolute magnitude exceeds the pre-registered practical threshold.
- The result is reproducible across seeds.

The local/full optimization hypothesis receives support if:

- B_local* and B_full* differ on calibration data.
- The difference persists on held-out prompts.
- The held-out full-variance gap is statistically distinguishable from zero.

Use 5% relative effect as the initial practical-significance threshold. Freeze this threshold before execution.

### Mechanism not supported

If cross-token contributions remain negligible and local/full optima agree across all tested lag settings and both model scales, do not proceed directly to larger models.

Reassess the empirical value of this research branch.

A negative result still counts as a completed experiment if the protocol and independent audit pass.

## 15. Stop Conditions

Stop immediately if:

- Full-vocabulary q probabilities are not normalized.
- The q = p sanity test fails.
- Gradients contain NaN or Inf.
- Full-parameter gradients cannot be computed.
- The actual sampler distribution differs from the distribution used for centering.
- Hardware or framework incompatibility prevents the frozen configuration.

Do not replace full-parameter measurements with Logit-Space proxies without creating a new protocol version.

## 16. Required Deliverables

```text
experiments/EXP-002/
├── spec.md
├── protocol_freeze.md
├── result_audit.md
└── runs/
    ├── RUN-001/
    ├── RUN-002/
    └── RUN-003/
```

Each RUN must contain:

```text
run_manifest.json
metrics.csv
report.md
logs/
code/
verification/
checkpoints_manifest.json
```

Record model hashes, tokenizer hashes, dataset hashes, Git commits, hardware, software versions, random seeds, optimizer settings, sampler checkpoint IDs and actual Policy Lag.

## 17. Scope Limitations

EXP-002 does not establish a new Generalized Score Estimator.

It does not prove that the proposed function-space optimization has a nontrivial implementable solution.

It does not establish superiority on 27B models or general Agent benchmarks.

It only tests whether the statistical structures identified in EXP-001 appear in real Qwen3.5 policies and whether their magnitude justifies further theoretical and algorithmic work.

**Completion requires execution and independent audit, not positive experimental outcomes.**