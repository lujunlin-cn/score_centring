"""Launch the exact gated release. Repair only the post-checkpoint receipt window."""
import os
from pathlib import Path
import sys
import json
import hashlib
import fcntl
import shutil

RELEASE = Path("/root/work/hajimi2026/releases/gsc14-formal-16ebf7c")
SHA = "a1f5d19a25150e60bbb4af67aec39f5210dd219c47ef14b19e5be74eab661d19"
ROOT = Path("/root/work/filestorage/ckpt/exp003-v03-14b")
SEEDS = (2026121401, 2026121402, 2026121403)


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def recover(root, seed):
    from checkpoints import file_hash
    from runtime11 import publish
    from train11 import _batch
    import state14
    steps = [n for n in state14.SAVE_STEPS if (root / "checkpoints" / f"step_{n:02d}").exists()]
    if steps != list(state14.SAVE_STEPS[:len(steps)]):
        raise ValueError("Noncontiguous milestones")
    if not steps:
        return
    identity = read(root / "identity.json")
    key = digest(identity)
    if (identity["seed"] != seed or identity["release_sha256"] != SHA
            or identity["run_id"] != f"formal-{seed}" or read(root / "identity_sha256.json") != key):
        raise ValueError("Inconsistent execution identity")
    streak = 0
    history = []
    for n in range(1, steps[-1] + 1):
        folder = root / "steps" / f"step_{n:02d}"
        traces = [read(folder / f"group_{i:02d}.json") for i in range(8)]
        history.append(digest(traces))
        update = read(folder / "update.json")
        stats = _batch(traces, streak)
        streak = stats["empty_streak"]
        if (update["step"] != n or update["seed"] != seed
                or read(folder / "draw.json")["trace_sha256"] != history[-1]
                or any(update[k] != stats[k] for k in ("valid_tokens","mixed_groups","correct","empty_streak"))):
            raise ValueError("Update journal mismatch")
        receipt = None
        if n in steps:
            cp = root / "checkpoints" / folder.name
            receipt = read(cp / "checkpoint.json")
            if (read(cp / "seal.json") != file_hash(cp / "checkpoint.json")
                    or read(cp / "binding.json") != receipt["binding"]
                    or {k:v for k,v in receipt.items() if k != "files"} != state14._binding(key,n,history,traces)):
                raise ValueError("Damaged checkpoint binding")
        complete = dict(step=n, checkpoint=receipt, trace_sha256=history[-1])
        marker = folder / "complete.json"
        metric = root / f"metric_{n:02d}.json"
        if n == steps[-1] and (not marker.exists() or not metric.exists()):
            restored = state14.load_checkpoint(cp, key, n, history, traces)
            from recovery_gate import tensor_digest
            if any(tensor_digest(restored[i][0]) != update["state"][i]["master_sha256"] for i in range(4)):
                raise ValueError("Interrupted checkpoint master drift")
            publish(marker, complete)
            publish(metric, update)
        if read(marker) != complete or read(metric) != update:
            raise ValueError("Inconsistent published update")


def main():
    seed = int(sys.argv[1])
    if seed not in SEEDS or len(sys.argv) != 2:
        raise ValueError("Unexpected seed")
    if not os.path.ismount("/root/work/filestorage"):
        raise RuntimeError("Missing persistent storage")
    sys.path.insert(0, str(RELEASE / "code"))
    from release14 import validate_release, BASE_RELEASE
    manifest = validate_release(RELEASE, expected_sha256=SHA)["manifest"]
    sys.path.insert(0, str(BASE_RELEASE / "code"))
    root = ROOT / str(seed)
    root.mkdir(exist_ok=True, parents=True)
    lock = (root / "run.lock").open("a+b")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.set_inheritable(lock.fileno(), True)
    print("EXP003_START", seed, manifest["git_sha"], SHA, shutil.disk_usage(ROOT), flush=True)
    recover(root, seed)
    os.environ["GSC_REPLAY_LAST"] = "1"
    os.environ.pop("GSC_STEP1_RESTARTED", None)
    os.chdir(RELEASE / "code")
    os.execv(sys.executable, [sys.executable, "-Bu", "long14.py", "--release-sha", SHA,
                             "--seed", str(seed), "--run-id", f"formal-{seed}", "--root", str(ROOT)])


if __name__ == "__main__":
    main()
