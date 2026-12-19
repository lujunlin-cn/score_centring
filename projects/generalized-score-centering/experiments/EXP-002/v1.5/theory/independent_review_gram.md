# Independent review of Gram-risk identifiability and the C23 identity

Review scope: TASK-055, EXP-002 v1.5. This review checks the mathematical
claims in `joint_boundary.md` against the frozen protocol and the archived
0.6B RUN-003 evidence. It does not review the still-running 1.7B execution.

## Verdict

The fixed-trajectory C23 identity is valid under the stated conditional model.
The current evidence supports a descriptive reduction in full-parameter
reconstruction MSE for one frozen Qwen3-0.6B snapshot. Neither the identity nor
the Gram records identify a multi-step training variance, a reward improvement,
or a general LLM benefit. The paper text should retain these limitations in the
main theorem statement.

## What is identified

For a fixed trajectory, fixed reward coefficients, fixed sampler rows and a
fixed learner, the score-to-parameter VJP at position `h` is a fixed linear map
`A_h` from the score cotangent. All cross-token parameter sharing is included
in `A_h`. If C23 uses independent conditional resamples at positions and its
decoder is conditionally unbiased, then

\[
 E[M\mid L]=C,
 \qquad
 E[\|M-G\|^2-\|C-G\|^2\mid L]
 =E[\|M-C\|^2\mid L]\ge 0.
\]

The equality is conditional on the frozen support and the complete layer
aggregate. It is an algebraic conditional-expectation statement. It does not
assert that every realized group has a positive reduction. The C23 average
reduces the conditional-count component by the factor `1/24`, so the reduction
of that component relative to one MC6 draw is `23/24`. Here the conditional
mean is restricted to the observed support. It is not the full-vocabulary
sampler distribution because unobserved labels remain absent from a packet.
Support randomness and this shared tail bias therefore remain outside this
component, together with decoder quantization, numerical error and any
learner/sampler mismatch.

The 12 by 12 full-parameter Gram matrix identifies the realized squared norms
and pairwise cross terms for the twelve recorded directions. Therefore it can
verify the exact per-group decomposition

\[
 \|M-G\|^2-\|C-G\|^2
 =\|M-C\|^2+2\langle M-C,C-G\rangle .
\]

This is sufficient for the frozen empirical MSE comparisons in the protocol.

## What is not identified

One realized Gram matrix does not identify `A_h`, the conditional covariance
operator `Gamma_h`, or the unobserved expectation
`tr(A_h Gamma_h A_h^T)`. The Gram records give a lower-dimensional projection
of the risk geometry. The lower-bound construction in `robustness.md` applies
to an abstract linear-map class and known input directions. It must be labeled
as a partial-identification result. It cannot be presented as an exact estimate
of the neural network's conditional risk unless the required direction span,
Jacobian data and numerical error bound are independently recorded.

The finite precision checks are also separate from the exact identity. FP64
Gram accumulation and zero identity residuals show internal arithmetic
consistency for the stored rows. They do not establish that the stored rows
equal exact real-valued gradients. The `2e-6` probability-row gate validates
normalization, not the error of a full parameter VJP.

## Scope of the 0.6B evidence

RUN-003 has three seeds, 24 groups and 192 responses. The independent audit
reproduces the C23 versus MC6 reduction of `30.0944%` with a paired bootstrap
interval of `24.3003%` to `37.2395%`. The result is descriptive because the
development set is small and is not the frozen confirmation set. It supports
the fixed-map conditional-risk prediction for that Qwen3-0.6B snapshot only.

The observed cross term is not zero group by group. That is expected. The
theorem makes the cross term zero after the specified conditional expectation,
while the finite realized sample can have either sign. The archived signs and
the Gram identity should both remain reported.

## Required wording changes

1. Replace any unqualified statement that C23 “eliminates `23/24` of gradient
   variance” with “reduces the conditional-count component by `23/24` in the
   fixed-trajectory ideal channel.”
2. Replace “Gram risk is identified” with “the realized twelve-direction Gram
   risk is identified; the latent conditional risk is only partially
   identified.”
3. State that the UMVU and sufficiency results are for the specified packet
   channel and comparison class. They do not establish optimality after
   changing the support interface, adding side information, or merging
   independently supported replicas.
4. Keep numerical-path agreement, packet replay, finite denominators and
   bootstrap gates as empirical requirements. They are not consequences of the
   conditional identity.
5. Do not describe the 1.7B A32 run as a Score Centering training comparison.
   The frozen v1.5 formal arm trains the ordinary-score A learner and uses the
   resulting checkpoints for fixed-trajectory confirmation. A training-benefit
   claim would require a matched SC arm, shared rollouts and a separate
   multi-step statistical analysis.

## Decision

**Theory status: PASS with scope restrictions.** The fixed-trajectory theorem,
the packet-capacity accounting and the independent-support counterexample are
usable as a theory contribution when these restrictions are explicit. The
1.7B run is necessary for the planned scale replication and confirmation
gates, but even a passing 1.7B confirmation will not by itself validate
multi-step optimization gains or real-training reward improvements.
