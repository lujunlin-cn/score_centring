# Diagnostic Reuse Engineering Result

This engineering note is derived from the pinned archives `g03_confirmation_b.tar.gz` and `acceleration_b.tar.gz`. It does not modify the frozen protocol or formal results.

## Exact archive checks

- `g03_confirmation_b.tar.gz` SHA-256 `a4551615ff82980df97c40963b22ac79844353b899daee517b4f938d0071d1f0`
- `acceleration_b.tar.gz` SHA-256 `6d37ed1915b22afd599432a09813e7a2ff5c122a7eacc903c08494ca09e5b319`

## Reuse accounting

The archived confirmation responses contain 256 responses per model. There are no duplicate complete responses. Across eight original time segments per response, the 0.6B archive has 36 repeated single-lane segment keys and the 1.7B archive has one. A complete paired segment key, including both lane prefixes and segment boundaries, has no repeats for either model. These candidates are therefore not safe reuse units because the second lane, the exact graph, and the complete output-head cotangent remain part of the identity.

The five 0.6B conditions would generate 480 diagnostic groups from 96 frozen groups. The two 1.7B conditions would generate 96 diagnostic groups from 48 frozen groups. Full behavior generation is consequently a larger guaranteed duplication than complete gradient reuse. The existing frozen initial-policy cache is the appropriate exact optimization for that duplication.

## Full VJP evidence

The 32-token full-parameter probe measured four sequence VJPs per pair. The raw and centered output-head/parameter hashes differ for both lanes and both models.

- 0.6B sequence VJP time was 29.7278 seconds per pair.
- 1.7B sequence VJP time was 35.3903 seconds per pair.
- Post-update A and B BF16 checkpoint hashes are distinct for 0.6B.
- Repeated local VJPs at the same scalar are exact and can be reused within one graph. This reuse is already implemented in `fast_diagnostics.local_point`.

The direct raw-to-centered full-sequence merge is rejected. It would change the measured gradient because their BF16 adjoints differ. The formal diagnostics must continue to compute both sequence VJPs in the original order.

## Executable follow-up

`probe_sequence_reuse.py` performs the server-side exact test at lengths 32, 128, 512, or 1024. It hooks the actual BF16 output-head tensors, compares every interval byte-for-byte, and optionally computes both full parameter VJPs for an exact-cotangent candidate. It must be run on the pinned NPU checkpoint before any reuse is enabled.

`diagnostic_reuse.py` reproduces the archive counts and smoke evidence offline.

Conclusion: the safe optimizations from this line of investigation are frozen-initial hidden-state caching, repeated local VJP reuse, and exact duplicate detection. No raw/centered sequence-gradient reuse is justified by the available evidence.
