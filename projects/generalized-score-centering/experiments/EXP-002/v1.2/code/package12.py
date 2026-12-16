"""Pack the frozen 0.6B dependencies and v1.2 runner from a clean Git revision."""
import argparse
import gzip
import io
import json
from pathlib import Path
import sys
import tarfile

VERSION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VERSION.parent / "v1.1/code"))
from release11 import digest, git, read_sources


def package(revision, output):
    commit = git("rev-parse", "--verify", "--end-of-options", revision+"^{commit}").decode().strip()
    sources = {name: data for name, data in read_sources(commit).items()
               if name.startswith("code/") or name == "input_check.json"}
    prefix = git("rev-parse", "--show-prefix").decode().strip()
    selected = ["inputs.json", "protocol_freeze.md", "launch.sh"]
    selected.extend("code/"+p.name for p in sorted((VERSION/"code").glob("*.py"))
                    if not p.name.startswith("test_") and p.name != "package12.py")
    for name in selected:
        path = VERSION/name
        data = git("show", f"{commit}:{prefix}v1.2/{name}").replace(b"\r\n", b"\n")
        if path.is_symlink() or data != path.read_bytes().replace(b"\r\n", b"\n") or name in sources:
            raise ValueError(f"Changed or duplicate release input {name}")
        sources[name] = data
    registry = dict(protocol="EXP-002/v1.2", commit=commit,
                    files={k: digest(raw) for k, raw in sorted(sources.items())})
    sources["release.json"] = (json.dumps(registry, sort_keys=True, indent=2)+"\n").encode()
    stream = io.BytesIO()
    with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as archive:
            for name, data in sorted(sources.items()):
                info = tarfile.TarInfo(name)
                info.mode = 0o755 if name == "launch.sh" else 0o644
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
    data = stream.getvalue()
    with output.open("xb") as target:
        target.write(data)
    return dict(commit=commit, archive_sha256=digest(data), release_sha256=digest(sources["release.json"]),
                files=len(sources), size=len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision")
    parser.add_argument("output", type=Path)
    print(json.dumps(package(**vars(parser.parse_args()))))
