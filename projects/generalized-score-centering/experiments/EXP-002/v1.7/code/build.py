"""Build a deterministic, source-only zipapp from one committed tree."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "__main__.py": ROOT / "v1.7/code/paired.py",
    "packets.py": ROOT / "v1.7/code/packets.py",
    "data17.py": ROOT / "v1.5/formal/r5/data17.py",
    "question_table.json": ROOT / "v1.4/engineering/arm17/question_table.json",
    "fast_learner.py": ROOT.parent / "EXP-003/engineering/ascend-pair/fast_learner.py",
    "measure12.py": ROOT / "v1.2/code/measure12.py",
    "input12.py": ROOT / "v1.2/code/input12.py",
    "estimators12.py": ROOT / "v1.2/code/estimators12.py",
    "stats12.py": ROOT / "v1.2/code/stats12.py",
    "packet_codec.py": ROOT / "v1.4/code/packet_codec.py",
    "c23.py": ROOT / "v1.4/code/c23.py",
    "protocol_freeze.md": ROOT / "v1.7/protocol_freeze.md",
}


def build(path, revision):
    commit = subprocess.check_output(["git", "rev-parse", "--verify", revision + "^{commit}"],
                                     text=True, cwd=ROOT).strip()
    repo = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"],
                                        cwd=ROOT, encoding="utf-8").strip())
    with zipfile.ZipFile(path, "x") as out:
        out.writestr(zipfile.ZipInfo("commit"), commit)
        for name, file in SOURCES.items():
            data = subprocess.check_output(["git", "show", commit + ":" + file.relative_to(repo).as_posix()],
                                           cwd=repo)
            out.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    print(commit, sha256(path.read_bytes()).hexdigest(), path)


if __name__ == "__main__":
    build(Path(sys.argv[1]), sys.argv[2])
