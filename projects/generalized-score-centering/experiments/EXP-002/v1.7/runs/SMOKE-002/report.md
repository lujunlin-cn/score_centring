# Engineering verification on Qwen3-1.7B

The paired learner completed three updates on the same eight separate
engineering questions, 20,936 response tokens and five mixed-reward groups.
Each arm updated its independent master, saved 6,882,400,911 bytes and was
restored in a fresh process. The worker completed without the earlier
NPU graph destruction error. The CPU verifier independently opened the
original safetensors and the three restored masters.

The initial offline checker at 229bcbe compared two different reductions
with an assumed 2e-4 relative tolerance. That check failed. The optimizer
computes per-tensor FP32 norms before accumulating their squares, while
the geometry routine computes tiled FP64 products. Reapplying each operation
to the same actual displacement reproduced its own reported value.

| Method | Tensorwise FP32 L2 | FP64 L2 |
| --- | ---: | ---: |
| Full vocabulary | 0.00933130252 | 0.00933823001 |
| Six draws | 0.01000103274 | 0.01000857935 |
| Conditional redraws | 0.00931146700 | 0.00931833310 |

The new checker requires agreement with both tensor-based calculations
at relative tolerance 1e-9 and absolute tolerance 1e-16. It compares both
squared displacement errors and both parameter distances as well. The
preclip gradient norms come from two different reductions too. The saved
checkpoints permit independent recomputation of displacements only. The
actual clip is PyTorch's FP32 clip_grad_norm_ with max_norm=1, so a measured
FP64 update length can slightly exceed 0.01. The optimizer, selection criteria
and training code were frozen before formal dispatch. The numerical
reconciliation changes the offline evidence check only.

The portable archive on the D drive is
`exp002-v17-d22/d22-smoke-002-smoke.tar.gz`. See run_manifest.json and
proofs/2026121401_01.json for digests and job IDs. Scope is engineering only.
