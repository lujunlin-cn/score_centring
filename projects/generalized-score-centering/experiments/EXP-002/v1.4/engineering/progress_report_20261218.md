# EXP-002 v1.4 Progress Report

Date: 2026-12-18 (Asia/Shanghai)

Topology: one host, one container, six Ascend 910B2.

## Current status

The 0.6B engineering smoke and fresh-process replay are COMPLETE for RUN-006. The 24-group development phase has not started. The 1.7B arm17 engineering branch remains BLOCKED by an independent checkpoint-integrity finding.

## RUN-006 evidence

- Source commit 7f8a90178d68d3cdf818c8958ae082709ad324ae.
- Release SHA-256 2336b72c452fbb8d3878711d585b583e49b4c01d988e01007d020f0931ac64b8.
- Archive SHA-256 dfd862a5c39f57e51b62665d070df0b808316d53ac449c843f853d372e175721.
- Huanxin hx job j-ae616d020006163945ef07278975.
- Physical devices 0,1,4,5,6,7.
- Logical pairs 0,1, 2,3, 4,5.
- Seeds 2026121401, 2026121402, 2026121403.
- Three initial workers and three replay workers exited with code zero.
- Independent archive checker returned COMPLETE with 3/3 seed seals, 3/3 fresh-process replays, and 144 VJP calls.
- Development bootstrap was not produced because smoke has one engineering group per seed.

The constant-reward smoke seed uses the explicit engineering surrogate coefficient required by the frozen protocol. Its recorded rewards remain unchanged.

## Gate decisions

The 0.6B implementation release has an independent GPT subthread audit ending in IMPLEMENTATION_PASS. The audit is bound to the exact release and to the review bytes staged at the release root as implementation_audit.md. The staged review SHA-256 is 23d0f63d0426d466829a46f3508b1fd464baae918989163edcb7dce81d92ca2a.

This does not certify the scientific result. The next permitted experiment is the frozen 24-group 0.6B development run, subject to resource availability and the separate platform training-task submission.

## Resource block

The training-task form reports project accelerator availability as 2/8 cards. The test development environment still occupies six cards, so a six-card training task cannot be submitted from this state. The task form was left unsubmitted.

## 1.7B status

The 1.7B arm17 local suite passes its seven baseline tests, but independent fault injection showed that a modified checkpoint can still be accepted by finish() and verify. It remains BLOCKED until checkpoint master, BF16 projection, optimizer state, RNG state, and exception-stop handling are fixed and re-audited.

## Scope

No development metrics, bootstrap, training update, 1.7B result, or scientific conclusion is claimed by this report.
