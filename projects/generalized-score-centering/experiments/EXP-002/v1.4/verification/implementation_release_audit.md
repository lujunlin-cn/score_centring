# EXP-002 v1.4 Implementation Release Audit

## Reviewer identity and scope

This is an independent implementation audit by a same-platform GPT subthread. I did not author or modify the v1.4 implementation, did not participate in RUN-006 execution, and do not represent an external institution or Claude. The audit covers the frozen 0.6B release and the decision to start the approved 24-group development run. It does not certify a scientific result or replace the separate GPT result audit after development execution.

Reviewed inputs include protocol_freeze.md, v1.3 research_window_24h.md, the v1.4 code and engineering entry points, the release builder, the complete RUN-006 smoke archive, and the CPU receipt/statistics checker.

## Release identity

- Source Git commit SHA, full 40 hexadecimal characters: 7f8a90178d68d3cdf818c8958ae082709ad324ae.
- Release manifest release_sha256, full 64 hexadecimal characters: 2336b72c452fbb8d3878711d585b583e49b4c01d988e01007d020f0931ac64b8.
- RUN-006 archive SHA-256: dfd862a5c39f57e51b62665d070df0b808316d53ac449c843f853d372e175721.
- The release was rebuilt locally with engineering/build14.py --commit 7f8a90178d68d3cdf818c8958ae082709ad324ae. The generated file index and release hash exactly matched the execution freeze and the requested release identity.
- This audit was written after the release package was built. The audit file is excluded from the release manifest to avoid recursive hashing.

## Local implementation checks

- py -3.14 -B -m pytest -p no:cacheprovider verification/test_stats14.py verification/test_wires14.py passed 43 tests.
- py -3.11 -B verification/test_measure14.py passed 4 tests.
- py -3.11 -B verification/test_check_receipts14.py passed 6 tests.
- python -B -m compileall passed for v1.4 code, engineering, and verification sources.
- python -B code/input14.py reproduced development ID ec2ec34fb64c2b93c0f5a36f5fd726de786557a4b8592bb98de1548a29caf7fe and inputs manifest SHA-256 408473434e92b9cc3a337e637e51c0d24c2c066e2c7504b130c7d026efb339a1.
- The regression suite covers packet round trips, C23 conditional resampling, independent replicas, TOP32 tie ordering, active-token ordering, segmented causal VJP accumulation, 12 by 12 Gram checks, signed cross-term identities, byte and call accounting, bootstrap and deletion handling, malformed receipt rejection, replay immutability, and failure-closed behavior.
- A standalone Windows execution of verification/test_wires14.py could not run the pinned JAX subprocess because the local environment has no JAX installation. The CPU test suite passed under pytest. The pinned JAX path was exercised in the remote smoke environment and is included in the archived runtime and external check.

## RUN-006 smoke and replay checks

The archive contains 113 indexed evidence files. Every indexed member matched its recorded byte count and SHA-256. The archive root and the three seed journals were unpacked into a temporary directory before verification. The archive hash and every file hash were checked before reading evidence.

The independent CPU checker reproduced the following result from the archive.

- Status COMPLETE.
- Phase smoke.
- Three of three seed groups sealed.
- Three of three fresh-process replays verified.
- rows_sha256 6715fbe3054c3d1fa5e899e0d3e1235ec11878b3327a19d9e6d348b4e809fa7d.
- 11,998 histogram pairs checked.
- 3,707 conditional resampling checks passed.
- 8,229 deterministic-support checks passed.
- 61 undisclosed-tail checks recorded.
- 1 ambiguous-rounding case recorded and preserved.
- 144 VJP calls recorded.
- All three initial workers and all three replay workers exited with code zero.
- The independently regenerated analysis CSV files matched the archived external_check CSV files byte-for-byte.

The smoke execution freeze records Python 3.12.13, JAX 0.7.2 CPU, NumPy 1.26.4, torch 2.10.0+cpu, torch-npu 2.10.0, Transformers 5.5.4, verl 0.9.1, Triton import 3.2.0, triton-ascend 3.2.1, Linux aarch64, and one host with six Ascend 910B2 devices. The hardware receipt lists physical device IDs 0,1,4,5,6,7. The worker commands bind logical pairs 0,1, 2,3, and 4,5 to seeds 2026121401, 2026121402, and 2026121403, respectively. The pair descriptors, seed identities, execution digest, and controller logs agree.

The smoke run uses the explicitly frozen engineering surrogate when a smoke group has constant rewards. The archived rewards remain unchanged and the surrogate flag is recorded. Smoke summary status is therefore an engineering gate, not evidence for the 24-question scientific comparison.

## Development-run decision

The v1.4 implementation gate is satisfied for the approved 24-question development run. The release builder, release manifest, execution identity, input bindings, worker isolation, payload sealing, fresh-process replay, full backward path, Gram validation, and independent archive checks are mutually consistent.

The approval applies only to launching the frozen development protocol with the exact source commit, release hash, inputs, environment pins, seed mapping, and deadline recorded above. Development results must still be archived as a separate run and submitted for the independent GPT result audit. No bootstrap or scientific conclusion is inferred from RUN-006.

Release-root staging is satisfied. The identical audit bytes were placed at `/root/work/filestorage/hajimi2026/exp002-v14-release-7f8a901/implementation_audit.md` and hash-verified there as `23d0f63d0426d466829a46f3508b1fd464baae918989163edcb7dce81d92ca2a`.

## Limitations and residual checks

- The local Windows host cannot reproduce Ascend execution or the pinned JAX 0.7.2 runtime. Remote RUN-006 evidence and the archived external checker provide that execution evidence.
- The local re-run of check_receipts14.py did not have the pinned tokenizer file, so it reported tokenizer_verified=false. The archived remote external_check/verification.json reports tokenizer_verified=true, and the remote checker hash is 292ddb45934c093fb0b60c18a691d90e76b3b013926a711fa009ebcba2d7e836.
- The smoke archive is complete for its engineering phase but contains one group per seed and no development bootstrap. The 24-group development run remains necessary.
- Physical IDs are preserved in hardware.json, while the execution freeze stores logical pairs. The development launcher must retain the same physical-to-logical mapping in its new execution freeze.
- The implementation audit does not evaluate the truth of the research hypothesis, the 5% descriptive target, or any 1.7B training decision.

IMPLEMENTATION_PASS
