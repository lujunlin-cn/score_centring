# EXP-003 v0.6 real NPU smoke receipt

## Result

**SMOKE_COMPLETE**

- Environment instance `dl-498b8f9679563a3282887d38768de58a-0`
- Region `harbin-ascend-1`, pool 6
- Devices `Ascend910B2`, two visible cards
- Seed `2026121401`
- Smoke group `003`, 2,870 valid response tokens
- Release manifest `b45fbc1811050a79aa84672167c2ea20baa1f7b2bec781b2a29bdcc5a8eaf15f`
- Launcher release commit `f99c795af8b1d5db9593f242b793d6c3b95751a4`
- Smoke seal `0dc24d7b6cf69694d7a914b63a39ca6249ddb75005757b5327347c0974875712`
- Shell `exit_code=0`

## Gates observed

- The separate sampler replay reproduced the frozen v0.5 trace and packet stream before VJP execution.
- Fifteen full-parameter directions were evaluated across four lanes and four parameter stages.
- Both workers completed the four Gram stage barriers.
- The worker receipts recorded full coverage of 14,768,307,200 parameters and 443 tensors.
- Same-weight probability checks passed at the frozen `2e-6` threshold.
- The sealed group boundary was replayed after the full VJP before `SMOKE_COMPLETE`.

## Platform task

The development smoke was submitted with `hx submit` as job `j-b2bcddd50ebaa5fc3b1073ebbc8f`. Its terminal state was `SUCCEEDED` with shell exit code 0. The formal three-seed platform tasks were then submitted through the Huanxin training-task page with two Ascend 910B2 cards, 40 CPU cores, 480 GB memory, `rlinfra V4`, high priority, checkpoint recovery enabled, and retry limit 20.

This receipt covers the engineering smoke only. The formal result remains pending until all three seed seals, automatic aggregation, and result audits exist.
