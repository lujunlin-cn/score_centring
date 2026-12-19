# R15 Split-Seed Submission Postmortem

## Final operational state

Three independent Qwen3-1.7B seed tasks are running on the training platform.
Each task uses one instance with two Ascend 910B2 cards, 40 CPU cores, and 480 GB memory.
The checkpoint root is `/root/work/filestorage/ckpt/exp002-v15-r15`.

The persistent checkpoint mount contains initialized identities and schedules for all three seeds.
At the last check, the training log-group counts were seed `2026121401` = 1, seed `2026121402` = 1, and seed `2026121403` = 3.

## Why submission took so long

1. The initial six-card task was changed to split seeds without first validating the platform form semantics. A copied form produced two one-card instances for one submission.
2. R11 failed because the rollout receipt omitted `rng.torch`. The failure was a protocol-implementation mismatch caught only on a real NPU run.
3. The first R12 submission used shell redirection. The platform command wrapper removed the redirection and temporary script creation failed.
4. The next submission reused generated release directories. The guard correctly rejected existing destinations, but this appeared as immediate task failure until logs were inspected.
5. R12 then exposed `row_error` as a list while the verifier required a scalar maximum error.
6. R13 remote generation introduced a mechanical `row_errorss` typo during text replacement.
7. R14 fixed the scalar error but still omitted `rng.torch` in the remote patch script. R15 finally combined both receipt fixes.

## Corrective practices

- Validate instance count, card count, CPU, and memory from the submitted task detail page, not only from form state.
- Use a single self-contained `python3 -c` entrypoint for platform commands. Avoid shell redirection and heredocs in the task form.
- Generate a unique release directory per task attempt. Preserve failed directories and logs.
- Run a real-environment preflight that checks every receipt field before launching the full loop.
- Treat the first NPU rollout as a gate. Do not submit all seeds until one task passes the receipt verifier.
- Keep the platform task name, seed, release revision, and checkpoint root in a manifest before submission.

## Scope of evidence

The current evidence establishes successful task initialization, correct resource allocation, persistent schedule creation, and entry into the first training log groups. It does not yet establish completion of all 32 updates or any final statistical conclusion.
