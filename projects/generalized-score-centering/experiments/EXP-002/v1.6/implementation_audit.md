# Implementation audit · EXP-002 v1.6

The implementation reads only immutable JSON receipts from the R16b confirmation
archive. It checks labels, symmetry, finite values, positive semidefiniteness
up to binary64 roundoff, and the presence of paired MC6/C23 replicas.

R1 constructs a minimum-rank Euclidean realization of each Gram with an
eigendecomposition. Therefore all reported dot products and squared distances
are determined by the recorded Gram, not by a logit-space proxy.

R2/R3 apply the same SGD rule to the realized vectors and keep separate MC6
and C23 parameter states. The output labels every trajectory as
`gram_exact_surrogate`. No full-model training claim is made by these scripts.

R4 copies measured timing and byte fields without recomputing them from a
proxy. Missing fields fail closed.
