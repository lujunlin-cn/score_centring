# Qwen3-1.7B fixed-trajectory diagnostic adapter

## Confirmation controller

`build_confirmation_inputs.py` derives the frozen `author_test[761:905]`
manifest from the v0.5 archive. It validates the source hash, the 144-row
interval, the semantic-ID digest, and the three contiguous 48-question seed
slices. It refuses changed content.

`controller17.py` loads one frozen A32 checkpoint and runs one seed on its
assigned logical pair. It commits the behavior trace and both packet replicas
before computing twelve full-parameter Gram directions. Replayed groups must
match the trace and packet bytes. A seed with zero correct rewards fails closed.

The six-card launcher is `launch_confirm17.sh`. Set `GSC_V15_FREEZE`,
`ASCEND_VISIBLE_DEVICES`, and the release paths in the execution environment.
The three processes use pairs `0,1`, `2,3`, and `4,5` for seeds
`2026121401`, `2026121402`, and `2026121403`.

`diag17.py` is the 1.7B learner-side adapter for the v1.5 held-out replay. It
uses the reviewed causal `block_replay.teacher_logits` path and the frozen v1.4
packet encoder. The causal graph is retained while score derivatives are
scattered back to the original time-major logits, so the sparse author methods
and the packet methods share one parameter-space VJP implementation.
The parent launcher must put the flat release modules on `sys.path` before
calling it.

The exact entry points are:

```python
pairs, lengths = encode_parts(parts, trace, auxiliary_key)
accumulate_method(model, prompt, parts, trace, pairs, "L0", gradients)
accumulate_method(model, prompt, parts, trace, pairs, "TOP32.0", gradients)
accumulate_method(model, prompt, parts, trace, pairs, "Ptail.0", gradients)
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
with `wires14.histogram_scores`. TOP32 and Ptail use the pinned author score
worker through `wires14.author_scores`, which receives only the sparse packet
and current learner logits. The adapter checks the full 12-label gradient
layout and never substitutes behavior probabilities for an undisclosed tail.
