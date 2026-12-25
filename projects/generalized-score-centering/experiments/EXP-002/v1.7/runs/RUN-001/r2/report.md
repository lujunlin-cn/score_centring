# D22-C paired 1.7B updates

The table compares distances to the independently evolving full-vocabulary learner. Each ratio pools squared distances over the three seeds before division. Positive gains indicate a smaller pooled distance.

| Update | Six draws | Conditional redraws | Gain | Seeds improved | Seed gain SD |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7.044525e-06 | 4.256575e-06 | 39.576% | 3/3 | 17.964% |

## Separately generated validation responses

Each row uses four validation prompts per seed, eight responses per prompt. The same validation prompts were used for all arms. These descriptive measurements are distinct from the rewards of the single shared training sampler.

| Update | Full vocabulary | Six draws | Conditional redraws |
| ---: | ---: | ---: | ---: |
| 1 | 44/96 | 48/96 | 42/96 |

## Costs

Total response tokens 107,863. Joint update wall time 4094.5 s. Conditional redraws added 30.90 attributed seconds across 3 batches (0.28652 ms per valid token). Total conditional sampling time was 39.51 s.

Aggregate squared displacement error reduction per additional second was 2.706311e-07.

The serial cost model assigns shared stages once per arm and excludes diagnostic comparisons and checkpoints. The separate checkpoint-inclusive column adds saving time. HBM is peak allocated memory. Device traffic includes dense inputs and returned gradients. The 96-bit message is a logical sampler interface. Transfer inside rollout and master projection are included in rollout and optimizer times. Arm order may affect timings. Joint update wall excludes initialization, validation and restart verification.

Three seeds and four validation prompts give limited evidence on task accuracy. Beyond the first update gradient differences include evolving parameter states. The optimizer clips using FP32 reductions. The trajectory comparisons use FP64 products.
