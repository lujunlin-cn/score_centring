"""Create an R16 release that wires the verified 1.7B fast learner into R15.

The scientific protocol is unchanged. This patch only changes the learner
backward implementation from the old prefix replay to the previously audited
fast_learner path.
"""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys


src, dst_name, seed = sys.argv[1:4]
src = Path(src)
dst = Path(dst_name)
if dst.exists() or dst.is_symlink():
    raise SystemExit(f"destination exists: {dst}")
shutil.copytree(src, dst)

r5 = dst / "r5.py"
text = r5.read_text(encoding="utf-8")
old_import = "    from kv_replay import accumulate_prefix\n"
if old_import not in text:
    raise SystemExit("R15 import anchor is missing")
text = text.replace(old_import, "    from fast_learner import prepare_buckets\n", 1)

anchor = "\ndef run_seed(seed, root):\n"
if anchor not in text:
    raise SystemExit("R15 run_seed anchor is missing")

fast_function = r'''

def accumulate_prefix(learner, prompt, parts, rewards, arm, accumulated):
    """Use the audited width-two fast learner without changing the objective."""
    import torch
    from fast_learner import replay as fast_replay
    from interfaces import advantages
    from objective import backward_fp32

    device = next(learner.parameters()).device
    advantage = torch.tensor(advantages(rewards), dtype=torch.float32,
                             device=device)
    start = 0
    for ids_cpu, q_cpu, lengths in parts:
        learner.zero_grad(set_to_none=True)
        width = len(lengths)
        inputs = torch.tensor([prompt] * width, device=device)
        mask = (torch.arange(len(ids_cpu), device=device)[:, None]
                < torch.tensor(lengths, device=device))
        factors = mask * advantage[start:start + width]
        ids = ids_cpu.to(device)
        q = q_cpu.to(device) if arm == "B" else None
        terms = fast_replay(
            learner, inputs, ids, q, factors, arm,
            tail=True, vector_b=True,
        )
        backward_fp32(learner, terms, accumulated)
        del terms, ids, q, inputs, factors
        start += width
    if start != 8 or len(rewards) != 8:
        raise ValueError("Incomplete prompt group")
'''
text = text.replace(anchor, fast_function + anchor, 1)

old_learner = "    learner = TrialLearner(learner_model)\n"
new_learner = (
    "    learner = TrialLearner(learner_model)\n"
    "    prepare_buckets(learner.model)\n"
)
if old_learner not in text:
    raise SystemExit("R15 learner anchor is missing")
text = text.replace(old_learner, new_learner, 1)

old_config = '        arms=["A"], execution_sha256=os.environ.get("GSC_R5_COMMIT", R4_FREEZE),\n'
new_config = (
    '        arms=["A"], execution_sha256=os.environ.get("GSC_R5_COMMIT", R4_FREEZE),\n'
    '        acceleration_path="fast_learner.tail_vector_b",\n'
)
if old_config not in text:
    raise SystemExit("R15 config anchor is missing")
text = text.replace(old_config, new_config, 1)
r5.write_text(text, encoding="utf-8")

launch = dst / "launch_r15_seed.sh"
if not launch.exists():
    raise SystemExit("R15 launcher is missing")
launch_text = launch.read_text(encoding="utf-8")
launch_text = launch_text.replace("launch_r15_seed.sh", "launch_r16_seed.sh")
launch_text = launch_text.replace("r15", "r16")
launch_text = launch_text.replace("R15", "R16")
launch.unlink()
new_launch = dst / "launch_r16_seed.sh"
new_launch.write_text(launch_text, encoding="utf-8")

manifest_path = dst / "release.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
manifest["revision"] = "r16"
manifest["files"].pop("launch_r15_seed.sh", None)
manifest["files"]["launch_r16_seed.sh"] = sha256(new_launch.read_bytes()).hexdigest()
manifest["files"]["r5.py"] = sha256(r5.read_bytes()).hexdigest()
raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
manifest_path.write_bytes(raw)
digest = sha256(raw).hexdigest()
print(json.dumps({
    "revision": "r16",
    "release_sha256": digest,
    "acceleration_path": "fast_learner.tail_vector_b",
    "destination": str(dst),
}, sort_keys=True), flush=True)
