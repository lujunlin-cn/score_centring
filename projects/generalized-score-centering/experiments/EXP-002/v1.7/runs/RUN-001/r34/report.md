# D22-C paired 1.7B updates

The table compares distances to the independently evolving full-vocabulary learner. Each ratio pools squared distances over the three seeds before division. Positive gains indicate a smaller pooled distance.

| Update | Six draws | Conditional redraws | Gain | Seeds improved | Seed gain SD |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7.044525e-06 | 4.256575e-06 | 39.576% | 3/3 | 17.964% |
| 2 | 1.625877e-05 | 9.334315e-06 | 42.589% | 3/3 | 5.442% |
| 3 | 3.121097e-05 | 1.949563e-05 | 37.536% | 3/3 | 2.566% |
| 4 | 3.987428e-05 | 2.493063e-05 | 37.477% | 3/3 | 6.281% |

## Separately generated validation responses

Each row uses four validation prompts per seed, eight responses per prompt. The same validation prompts were used for all arms. These descriptive measurements are distinct from the rewards of the single shared training sampler.

| Update | Full vocabulary | Six draws | Conditional redraws |
| ---: | ---: | ---: | ---: |
| 1 | 44/96 | 48/96 | 42/96 |
| 4 | 50/96 | 48/96 | 43/96 |

## Costs

Total response tokens 411,208. Joint update wall time 22543.1 s. Conditional redraws added -3364.72 attributed seconds across 12 batches (-8.18254 ms per valid token). Total conditional sampling time was 150.75 s.

Incremental cost was nonpositive, so the per-extra-second statistic is undefined.

The serial cost model assigns shared stages once per arm and excludes diagnostic comparisons and checkpoints. The separate checkpoint-inclusive column adds saving time. HBM is peak allocated memory. Device traffic includes dense inputs and returned gradients. The 96-bit message is a logical sampler interface. Transfer inside rollout and master projection are included in rollout and optimizer times. Arm order may affect timings. Joint update wall excludes initialization, validation and restart verification.

Three seeds and four validation prompts give limited evidence on task accuracy. Beyond the first update gradient differences include evolving parameter states. The optimizer clips using FP32 reductions. The trajectory comparisons use FP64 products.
