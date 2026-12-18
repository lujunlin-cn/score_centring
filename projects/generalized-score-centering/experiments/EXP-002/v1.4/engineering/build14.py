"""Build a one-file deployer from Git, with a content-addressed release on shared storage."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import zlib

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def build(commit):
    commit = git("rev-parse", "--verify", commit + "^{commit}").decode().strip()
    names = git("ls-tree", "-rz", "--name-only", commit, "--", "code", "inputs.json",
                "protocol_freeze.md", "verification/test_wires14.py", "engineering/training14.sh")
    files = {}
    for name in names.decode().strip("\0").split("\0"):
        raw = git("show", f"{commit}:./{name}")
        if name.endswith(".py"):
            compile(raw, name, "exec")
        files[name] = raw.decode("utf-8")
    hashes = {k: sha256(v.encode()).hexdigest() for k, v in files.items()}
    index = {"protocol": "EXP-002/v1.4", "git_sha": commit, "files": hashes}
    files["release.json"] = json.dumps(index, sort_keys=True, indent=2) + "\n"
    pin = sha256(files["release.json"].encode()).hexdigest()
    payload = json.dumps(files, sort_keys=True).encode()
    packed = base64.b64encode(zlib.compress(payload, 9)).decode("ascii")
    source = f'''import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
import zlib

raw = zlib.decompress(base64.b64decode({packed!r}))
if sha256(raw).hexdigest() != {sha256(payload).hexdigest()!r}:
    raise ValueError("Corrupt release archive")
files = json.loads(raw)
release = Path("/root/work/hajimi2026/releases/gsc14-{commit[:12]}")
if not release.exists():
    temp = release.parent / uuid.uuid4().hex
    temp.mkdir(parents=True)
    for name, content in files.items():
        target = temp / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(content.encode())
    temp.rename(release)
for name, content in files.items():
    if (release / name).read_bytes() != content.encode():
        raise ValueError("Conflicting release " + name)
print("DEPLOYED", release, "{pin}", flush=True)
if sys.argv[1:]:
    if len(sys.argv) != 3 or not sys.argv[1].startswith("RUN-"):
        raise ValueError("Only the short engineering smoke can run via this deployer")
    os.execl("/bin/bash", "bash", str(release / "engineering/training14.sh"),
             "smoke", "{pin}", "--name", sys.argv[1], "--deadline", sys.argv[2])
'''
    compile(source, "deploy14.py", "exec")
    return source.encode(), dict(index, release_sha256=pin, deployer_sha256=sha256(source.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    script, info = build(args.commit)
    if args.output:
        with args.output.open("xb") as f:
            f.write(script)
    print(json.dumps(info, sort_keys=True))
