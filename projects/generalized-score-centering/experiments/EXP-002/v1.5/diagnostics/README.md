# Qwen3-1.7B fixed-trajectory diagnostic adapter

`diag17.py` is the 1.7B learner-side adapter for the v1.5 held-out replay. It
uses the reviewed `fast_learner.replay` path and the frozen v1.4 packet encoder.
The parent launcher must put the flat release modules on `sys.path` before
calling it.

The exact entry points are:

```python
pairs, lengths = encode_parts(parts, trace, auxiliary_key)
accumulate_method(model, prompt, parts, trace, pairs, "L0", gradients)
accumulate_method(model, prompt, parts, trace, pairs, "MC6.0", gradients)
accumulate_method(model, prompt, parts, trace, pairs, "C23.0", gradients)
accumulate_difference(model, prompt, parts, trace, pairs, "MC6.0", gradients)
```

Each `parts` item is the existing `(tokens, normalized, lengths)` tuple from
`runtime11.draw`. `model` is the A32 Qwen3-1.7B learner on one local NPU.
`gradients` is the existing CPU FP32 accumulation dictionary consumed by
`objective.backward_fp32`. The functions never update parameters and reject a
non-1.7B parameter layout.

The decoded MC6/C23 distributions are reconstructed from the 12-byte packets
with `wires14.histogram_scores`. The adapter checks nonnegativity, normalization
and the 2e-6 row tolerance before moving one width-two block to the NPU.

TOP32 and Ptail are deliberately rejected. Their packets expose only sparse
head information, so replacing the unknown tail with behavior probabilities
would change the frozen experiment. A separate sparse-head objective must be
bound before those two methods can be reported.
