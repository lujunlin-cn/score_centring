# Restricted recovery literature review

Date: 2026-12-17. This file is a novelty audit for EXP-002 route one. It does not approve a new protocol.

## Direct precedent: conditioning on the set of distinct sampled units

Sampling texts on probability-proportional sampling with replacement derive the Hansen-Hurwitz estimator conditional on the observed distinct set and draw counts. The exact conditional law is proportional to

\[
 \prod_{i\in S}q_i^{k_i}/k_i!,\qquad k_i\ge1,\quad\sum k_i=n.
\]

Félix-Medina, *Analytical expressions for Rao-Blackwell estimators in adaptive cluster sampling*, J. Stat. Plann. Inference 84 (2000), Section 4.2, pp. 233--234, DOI 10.1016/S0378-3758(99)00138-X, gives the same Rao-Blackwell structure for with-replacement designs. Ardilly and Tillé, *Sampling Methods: Exercises and Solutions* (2006), exercises on PPS with replacement and Hansen-Hurwitz estimators, give the same conditional-count calculation. These are direct precedents for the ideal conditional mean.

This project must therefore avoid claiming that conditioning on the distinct support or averaging an independent conditional count is itself new. The potentially new objects are the exact fixed-message code, the restriction that probabilities are revealed only for sampled labels, the joint byte budget, and a full-parameter gradient risk bound under an explicitly stated interface.

## Probability-revealing samples and conditional access

Onak and Sun, *Probability-Revealing Samples*, AISTATS 2018, define a sample carrying its label and the probability of that label. Sections 1--2 and Algorithm 3 / Lemmas 6.1--6.2 (pp. 1--2, 7--8) use this stronger observation to test distributional properties. This is direct precedent for messages of the form `(label, q_label)`. It does not prove the present multi-position gradient theorem or fixed 96-bit reversible coding.

Chakraborty, Kumar and Meel, *Support Size Estimation: The Power of Conditioning*, MFCS 2023, Definitions 5--6 and Theorems 1--2, define conditional-sampling and conditional-evaluation oracles. Their lower and upper bounds show that access to a chosen support changes identifiability. The current interface is weaker and must state that only labels already sampled from a frozen row may be queried.

Canonne and Rubinfeld (2014), Definition 1, formalize dual access to samples and pointwise probability evaluation. Any implementation that can request arbitrary token probabilities must be analyzed under this stronger model and cannot cite the passive-support theorem unchanged.

## Quantized side information and finite communication

Wetterwald, Shayevitz and Wigger, *Estimation with Quantized Parameter Side-Information*, arXiv:2610.11960v1 (8 Oct 2026), Theorems 1--2, gives minimax 1/(n k^2) bounds when a helper sends a k-level deterministic parameter quantization before the estimator sees n samples. The Bernoulli case is explicit in equation (10). It is a near neighbor for finite-message risk, but it is a different interface: the helper knows the parameter exactly, can send a deterministic message, and the receiver sees independent observations. It does not enforce exact unbiasedness or retain sampled labels.

Babu et al., *Unbiased Quantization of the L1 Ball*, AISTATS 2025, Theorems 5.1--5.4, gives rate-optimal unbiased vector quantization under communication limits. Its type-based simplex/L1 constructions are a close coding precedent. The current code's conditional probability-vector quantization should be compared against this literature. The project must not call the fixed 96-bit construction a first unbiased finite-message quantizer.

## What survives as a defensible contribution

A defensible theory claim needs all of the following.

1. An explicit information model. State whether the sender sees all probabilities, only probabilities of sampled labels, the full count histogram, or the sample order.
2. A fixed cost model. Count model calls, bytes, CPU random bits, and any public randomness separately. A result comparing 96 bits with 24 conditional simulations is not a free-lunch result.
3. A target. Distinguish scalar reward, a fixed score vector, a full gradient vector, and policy update risk. PSD covariance improvement for the conditional law does not imply every fixed realized packet has lower squared error.
4. Exactness. Distinguish distribution-free unbiasedness, fixed-table unbiasedness, and a bounded-bias/minimax criterion.
5. A baseline. Keep single-winner MC, unordered six-draw MC, 18-bit per-draw MC, ideal conditional Rao--Blackwell, and the proposed finite packet.

The exact-q channel has a basic identifiability counterexample. For a binary row
`q=(theta,1-theta)` and scores `(0,1)`, one observed label plus its exact
probability identifies the target mean exactly. Thus the safe theorem is a
conditional residual-count statement after fixing the observed support and
revealed probabilities. It is not an unconditional minimax lower bound for
estimating a full row from scratch.

## Reviewer risk register

- Rao-Blackwell conditioning on an observed distinct support is not novel.
- Probability-revealing samples are an established observation model.
- Finite-message unbiased quantization is established.
- Deterministic parameter quantization can attain 1/(n k^2) minimax order under stronger side information.
- The exact combination of passive sampled-label access, a reversible fixed 96-bit packet, shared full-gradient geometry, and a non-asymptotic uniform unbiased lower bound remains unlocated in this search. It requires a broader search before being called novel.
- The current code has exact finite enumerations, but a real-model claim still needs independent implementation review, a clean packet-vs-MC cost comparison, and model-specific confirmation.

## Required citation links

- https://proceedings.mlr.press/v84/onak18a/onak18a.pdf
- https://drops.dagstuhl.de/storage/00lipics/lipics-vol272-mfcs2023/LIPIcs.MFCS.2023.33/LIPIcs.MFCS.2023.33.pdf
- https://arxiv.org/pdf/1402.3835v1
- https://arxiv.org/pdf/2610.11960
- https://openreview.net/pdf?id=AdXSZNm3SL
- https://ndl.ethernet.edu.et/bitstream/123456789/59985/1/57.pdf
