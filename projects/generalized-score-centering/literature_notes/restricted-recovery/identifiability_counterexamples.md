# Exact probability disclosure: identifiability counterexamples

## Binary row

Let `q=(theta,1-theta)`, `s=(0,1)`, and draw one winner `X`. If the interface sends the label and its exact probability, then

* if `X=1`, the receiver knows `q_1=theta` and computes `mu=1-theta`;
* if `X=2`, the receiver knows `q_2=1-theta` and computes `mu=q_2`.

Thus a one-sample estimator has zero risk for every `theta` in `(0,1)`. Any lower bound of the ordinary Bernoulli sample mean variance `theta(1-theta)` is false under this exact-q interface.

## Why this matters

An exact real probability is side information, not merely a metadata label. If the probability vector belongs to a low-dimensional or otherwise identifiable family, one observed probability can identify the unobserved coordinates. A theorem that ignores this channel cannot claim a universal minimax lower bound.

## Safe theorem boundary

The conditional packet theorem remains valid after conditioning on the observed support and its revealed probabilities. It compares the original count noise with an independent conditional-count reconstruction using the same revealed values. It does not lower-bound the total risk of estimating a full row from scratch.

Any total-risk theorem must choose one of these explicit models:

1. probabilities are public fixed side information and are excluded from the target-identification risk;
2. probabilities are quantized to a fixed finite alphabet and the model class prevents them from identifying the hidden coordinates;
3. the lower bound is conditional on a fixed disclosure sigma-field and only addresses residual count noise;
4. the theorem includes an identifiability term for the exact probability side channel.

The current route should not use the broad finite-mode polynomial-continuation lower bound under exact real probability disclosure.
