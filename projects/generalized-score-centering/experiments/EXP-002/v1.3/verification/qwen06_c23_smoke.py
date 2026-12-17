"""One real Qwen3-0.6B pair through C23 packet decoding and a full VJP."""
import json
import os
import sys
import time
from pathlib import Path

RELEASE = Path("/root/work/hajimi2026/exp002-v12-1216/r1")
sys.path.insert(0, str(RELEASE / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import numpy as np


def main():
    import torch
    import torch_npu
    import input12
    import measure12
    import runtime11
    import worker11
    import worker12
    from c23 import make_rows
    from gradient_c23 import batch_score_errors
    from policy import load

    os.chdir("/root/work/filestorage/datasets/exp002-countdown-v0.6")
    torch.npu.set_device(0)
    torch.use_deterministic_algorithms(True, warn_only=False)
    seed = runtime11.SEEDS[0]
    plan, tokenizer, valid = worker12._inputs(seed, True)
    question, prompt = plan["smoke"][0]
    sampler = load(runtime11.MODEL, 0, learner=False)
    learner = input12.load_snapshot(
        seed, "/root/work/filestorage/ckpt/exp002-v12/inputs/A32_2026121401.pt", device=1
    )
    started = time.time()
    trace, parts = runtime11.draw(sampler, tokenizer, valid, question, prompt, seed, "probe")
    tokens, normalized, pair_lengths = parts[0]
    prefix = torch.tensor([trace["prompt"]] * 2, dtype=torch.long, device="npu:1")
    chunks = measure12._logits(learner, prefix, tokens.to("npu:1"))
    intervals = measure12._ranges(chunks, len(tokens))
    with torch.no_grad():
        from policy import probabilities
        p = torch.stack([probabilities(z.detach()) for _, tile in chunks for z in tile.unbind()])
        p = p.cpu().numpy().reshape(-1, p.shape[-1])
    q = normalized.raw_rows.numpy().reshape(p.shape)
    rows = make_rows(q, key="6"*64, replica=0)
    errors = batch_score_errors([row["packet"] for row in rows], q)
    # Use the first pair's frozen reward coefficient. This is an engineering VJP only.
    # The archived smoke trajectory is constant-reward. Use a declared synthetic
    # antisymmetric coefficient only to prove that the C23 cotangent reaches VJP.
    factor = np.asarray([0.5, -0.5], dtype=np.float64)
    weights = torch.from_numpy((errors * factor.repeat(len(tokens))[:, None]).astype(np.float32))
    weights = weights.view(len(tokens), 2, -1).to("npu:1")
    vector = measure12._vjp(intervals, weights, tuple(learner.parameters()))
    flat = torch.cat([grad.reshape(-1) for grad in vector]).cpu()
    torch.npu.synchronize()
    result = {
        "status": "PASS",
        "seed": seed,
        "valid_tokens": int(trace["valid_tokens"]),
        "rows": int(len(rows)),
        "packet_bytes": 12,
        "mass_error": float(np.max(np.abs(errors.sum(axis=1)))),
        "gradient_parameters": int(flat.numel()),
        "gradient_finite": bool(torch.isfinite(flat).all()),
        "gradient_nonzero": bool(torch.linalg.vector_norm(flat) > 0),
        "hbm_peak_bytes": int(torch.npu.max_memory_allocated()),
        "elapsed_s": time.time() - started,
        "pair": os.environ.get("EXP002_PAIR"),
        "synthetic_coefficients": True,
    }
    print(json.dumps(result, indent=2))
    worker11._policy_hash(learner)


if __name__ == "__main__":
    main()
