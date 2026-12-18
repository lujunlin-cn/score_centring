"""Archive a sealed v1.4 run, preserving its original byte stream and per-file hashes."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import tarfile


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "development", "arm17"))
    parser.add_argument("run")
    parser.add_argument("--label", required=True)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--job")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    if not all(re.fullmatch("[A-Za-z0-9-]+", word) for word in (args.run, args.label)):
        raise ValueError("Invalid name")
    project = Path("/root/work/filestorage/hajimi2026")
    base = project.parent / "ckpt/exp002-v14"
    if args.mode == "development":
        base = base / "development"
    if args.mode == "arm17":
        base = base.with_name("exp002-v14-arm17")
    root = base / args.run
    if root.resolve() != root or not root.is_dir():
        raise ValueError("Wrong run folder")
    complete = root / "complete.json"
    if not args.partial and not complete.is_file():
        raise ValueError("Waiting for completion seal")
    if complete.is_file() and args.mode != "arm17":
        receipt = json.loads(complete.read_bytes())
        if sha(root / "logs" / receipt["attempt"] / "analysis/summary.json") != receipt["summary_sha256"]:
            raise ValueError("Analysis changed")
        print("SEAL", receipt)
    members = {}
    for prefix, folder in ((args.run, root), ("external_check", args.audit)):
        if folder is None:
            continue
        if not folder.resolve().is_relative_to(project.parent) or not folder.is_dir():
            raise ValueError("Wrong evidence folder")
        for path in sorted(folder.rglob("*")):
            if path.is_symlink():
                raise ValueError("Unexpected link")
            if path.is_file() and path.name != "run.lock" and path.suffix not in (".lock", ".pt"):
                members[prefix + "/" + path.relative_to(folder).as_posix()] = path
    if args.job:
        if not re.fullmatch("j-[0-9a-f]+", args.job):
            raise ValueError("Invalid hx job")
        folder, = (project / "hx-state").glob("*/jobs/" + args.job)
        for name in ("stdout.log", "stderr.log"):
            members["controller/" + name] = folder / name
    index = {k: {"bytes": p.stat().st_size, "sha256": sha(p)} for k, p in members.items()}
    folder = project / "exports" / args.label
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    archive = folder / "evidence.tar.gz"
    with tarfile.open(archive, "x:gz", compresslevel=3) as out:
        out.add(folder / "index.json", arcname="index.json")
        for name, path in members.items():
            out.add(path, arcname=name, recursive=False)
    with tarfile.open(archive) as saved:
        for name, item in index.items():
            with saved.extractfile(name) as stream:
                if file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError(f"File changed during archiving: {name}")
    print(json.dumps(dict(sha256=sha(archive), files=len(index), size=archive.stat().st_size,
                          remote=str(archive.relative_to(project)))))


if __name__ == "__main__":
    main()
