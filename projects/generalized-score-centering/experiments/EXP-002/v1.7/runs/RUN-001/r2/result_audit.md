# GPT Result Audit · D22-C R2

**PASS · COMPLETE for the three paired first updates.** The review covers
the portable evidence export and its checkpoint-derived verification records.
The four-update endpoint and its cost comparison are separate R3/R4 results.

## Evidence and method

The local export `d22-run-001-r2.tar.gz` has 269 files. Its SHA-256
`6abca25322057595c2d2678f2964cb9d2ae89258cc974620a2ff2ce4f4b40b65`
matches `run_manifest.json`. All 12 listed output hashes match the local
files. The export identifies commit `466c30b094b913745a5de95a41b285d873df7cbe`
and bundle `e3555af87cd766410a5f6f4bdcb8558c0ac4be2ad2277c5ca5247ca47f632dc7`.
The model, three seeds, optimizer, source fingerprint, packages and data
pins agree with the training execution freeze. I read the archive directly
and recomputed the checks below independently of the production table builder.

- Validated three step seals, all exported sealed file hashes, nine checkpoint
  digest references, three reload records, the three proof-to-reload links,
  and the six corresponding worker logs. All first updates share the same
  initial BF16 digest. Each seed has a common eight-group batch digest across
  all three learners. The expected mixed-group backward events, nonzero
  gradients, applied displacements and BF16 changes appear for all nine arms.
- Recovered each question's numbers and target from its prompt IDs and
  checked the SHA-256 of its sorted numbers and target. Independently parsed
  the last complete answer in each stored text with an arithmetic AST,
  fraction arithmetic and an exact number multiset check. All 192 training
  and 288 validation rewards matched. Checked token and q digest bindings,
  first EOS or 1,024-token termination, signed group centering, seeded
  streams, stream draw counts and token denominators. The four common
  validation IDs are disjoint from the 24 training IDs.
- Checked all 192 binary files and 107,863 paired positions. Independently
  split each 96-bit integer by support size and conditional state count.
  Removing the conditional rank yielded the same support and initial
  six-draw histogram rank in every pair. Counts by support size 1–6 were
  85,351, 15,252, 4,836, 1,788, 551 and 85. The 22,427 positions with
  support size 2–5 admit more than one positive six-draw histogram.

## Historical trajectory comparison

For each R16b seed, I compared the first eight group files in the D-drive
`exp002-v16-r16b/raw/exp002-v16-r16b/Qwen3-1.7B` backup with their first
update hashes and with the current traces. All 24 question IDs, prompts,
main stream keys, advantages and reward vectors matched. All 192 outcome
records matched, including tokens, text and per-response q digests. All
96 microbatch raw q hashes, stream seeds, device names and draw counts matched.

The two versions use different bookkeeping. R16b stored the raw hash also
as the effective hash, zero rounding residuals and digest-based stream
markers. R2 stores the FP64-normalized, FP32-cast center hash, signed
normalization residuals and generator states. All 96 effective hashes and
stream boundary encodings differ across versions. Taking the absolute
value of each new normalization residual exactly reproduced the archived
residual vectors. The scalar row error differed for 21/24 groups. Its
maximum was 2.877e−7 in R2, within the 2e−6 gate. Maximum recorded R2
rounding residual was 2.981e−8. These differences coexist with identical
sampled outputs. The historical learner used ordinary score A.

## Verified measurements

| Seed | Mixed groups | Tokens | Training correct / 64 | Six-draw squared distance | Conditional squared distance | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026121401 | 3 | 41,738 | 26 | 5.289424e−6 | 2.893545e−6 | 45.30% |
| 2026121402 | 3 | 38,054 | 23 | 2.579090e−6 | 2.247107e−6 | 12.87% |
| 2026121403 | 4 | 28,071 | 35 | 1.326506e−5 | 7.629072e−6 | 42.49% |

Squared distances compare the resulting FP32 masters with the full-vocabulary
reference. Their means were 7.044525e−6 and 4.256575e−6. The reduction from
the ratio of means was **39.5761%**. The sample SD of the three individual
reductions was **17.9641 percentage points**. Pooled squared preclip gradient
error fell by 39.5879%. All nine measured optimizer norms were below one,
so gradient clipping was inactive. All 85 mixed R1 single-group comparisons
hit the cap on both candidates and the reference.

For both gradients and displacements, independently recovered cosines from
two norms and the squared distance. Each exported checkpoint proof agreed
with the recorded tensorwise FP32 and tiled FP64 measurements within
1e−9 relative or 1e−16 absolute tolerance. The largest FP32-versus-FP64
relative norm difference was 0.0754%. First-step squared displacement error
and resulting squared parameter distance differed by at most 3.20e−14 in
absolute value, consistent with rounding the two updates before differencing.

Independently generated validation counts in full-vocabulary, six-draw and
conditional order were 15/15/14, 12/15/12 and 17/18/16 per seed, each out of
32. Pooled counts were **44/96, 48/96 and 42/96** respectively. The
conditional arm had fewer correct responses than the six-draw arm on all
three seeds. Only four distinct validation prompts were used. The shared
training count of 84/192 measures the fixed sampler.

## Cost and limits

I reproduced all nine rows of `costs.csv` and all three rows of
`contrasts.csv`. The serial attribution sums were 1,465.43 s for the full
reference, 2,003.58 s for six draws and 2,034.48 s with conditional redraws.
The conditional premium over six draws was 30.905 s (+1.54%). Total
attributed time exceeded the full reference by 38.83%. Conditional sampling
took 39.511 s. The observed reduction per extra attributed second was
2.70631e−7. Fixed arm order and timing variation limit interpretation.

Joint update wall time totaled 4,094.53 s. Initialization, endpoint
evaluation and reload verification added 93.67, 1,483.38 and 214.86 s in
their respective timers. Each candidate encoded 1,294,356 logical bytes.
The learner received 25,502,741,752 dense input bytes per arm across
the three updates, reconstructed from prompt sizes, padded width-two
lengths, dtype sizes and the mixed-group mask. Each update returned
6,882,299,904 gradient bytes per arm. The logical interface and measured
device traffic answer different cost questions.

The export contains checkpoint digests and derived proofs. Raw checkpoint
tensors, dense sampler rows and tokenizer files were outside the export.
Independent checks therefore establish consistency of the stored outputs,
hashes, decoded texts and checkpoint measurements. A repeat of NPU sampling
or direct remeasurement from weights would require those source files.
The supported finding is a smaller first-step distance on these three seeds.
Use R3 for the frozen fourth-step question. The observed validation counts
and hardware times provide no evidence of improved accuracy or speed.
