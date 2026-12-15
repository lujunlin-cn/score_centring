"""Archive one committed paired step. Only archive_receipt.json signals completion."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import subprocess
import tempfile


MANIFEST = "manifest.json"
RECEIPT = "archive_receipt.json"
SEAL = "seal.json"
BINDING = "binding.json"
CHUNK = 4 * 1024 * 1024  # hx get maximum in 0.3.4


def _name(value):
    # These names are also used on NTFS, where device names and case aliases matter.
    if (not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", value)
            or value.endswith(".") or re.fullmatch(r"CON|PRN|AUX|NUL|COM\d|LPT\d", value.split('.')[0], re.I)):
        raise ValueError(f"Unsafe archive name {value!r}")
    return value


def _receipt(raw, expected, identity):
    checksum = hashlib.sha256(raw).hexdigest()
    if expected is not None and checksum != expected:
        raise ValueError("Unexpected source manifest SHA-256")
    doc = json.loads(raw)
    if not isinstance(doc, dict) or doc.get("model") not in ("1.7B", "14B"):
        raise ValueError("Unknown model")
    if identity is not None:
        if not isinstance(identity, dict) or not identity.keys() <= doc.keys():
            raise ValueError("Missing expected checkpoint identity")
        actual = {key: doc[key] for key in identity}
        if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(identity, sort_keys=True, allow_nan=False):
            raise ValueError("Unexpected checkpoint identity")
    _name(doc.get("run_id"))
    if (type(doc.get("step")) is not int or not 0 < doc["step"] < 1_000_000
            or type(doc.get("seed")) is not int or doc["seed"] < 0):
        raise ValueError("Invalid step or seed")
    if not isinstance(doc.get("files"), list) or not doc["files"]:
        raise ValueError("Empty file inventory")
    names = {MANIFEST, RECEIPT, SEAL, BINDING}
    for item in doc["files"]:
        if not isinstance(item, dict) or type(item.get("bytes")) is not int or item["bytes"] < 0:
            raise ValueError("Invalid file size")
        name = _name(item.get("path")).lower()
        sha256 = item.get("sha256")
        if name in names or not isinstance(sha256, str) or not re.fullmatch("[0-9a-f]{64}", sha256):
            raise ValueError(f"Duplicate, reserved or invalid file entry {name}")
        names.add(name)
    if "ranks" in doc:
        ranks = doc["ranks"]
        if type(ranks) is not int or not 1 <= ranks <= 999:
            raise ValueError("Invalid rank count")
        shards = [f"{arm}_{rank:03d}.pt" for arm in ("A", "B") for rank in range(ranks)]
        if [item["path"] for item in doc["files"]] != ["trace.json", *shards]:
            raise ValueError("Incomplete paired checkpoint")
    receipt = {key: doc[key] for key in ("run_id", "model", "seed", "step", "files")}
    receipt["manifest_sha256"] = checksum
    links = {}
    if "ranks" in doc:
        links[SEAL] = checksum
    if "binding" in doc:
        if not isinstance(doc["binding"], str) or not re.fullmatch("[0-9a-f]{64}", doc["binding"]):
            raise ValueError("Invalid checkpoint binding")
        links[BINDING] = doc["binding"]
    return receipt, links


def _regular(path):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"Expected a regular file at {path}")
    return path


def _verify(path, item):
    if _regular(path).stat().st_size != item["bytes"]:
        raise ValueError(f"Size mismatch at {path}")
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch at {path}")


def _publish(path, *, data=None, source=None, item=None):
    """Link a flushed, verified temporary file without replacing an existing file."""
    if _regular(path).exists():
        if source is not None:
            _verify(path, item)
        elif path.read_bytes() != data:
            raise FileExistsError(f"Conflicting archive at {path}")
        return
    output = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(output.name)
    try:
        with output:
            if source is None:
                output.write(data)
            else:
                if _regular(source).stat().st_size != item["bytes"]:
                    raise ValueError(f"Size mismatch at {source}")
                with source.open("rb") as handle:
                    shutil.copyfileobj(handle, output, CHUNK)
            output.flush()
            os.fsync(output.fileno())
        if item is not None:
            _verify(temp, item)
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _hx_get(profile, project, source, dest, checksum):
    args = ["hx", "get", str(source), str(dest), "--profile", profile, "--project", project,
            "--chunk-size", str(CHUNK), "--resume", "--json"]
    if checksum:
        args.extend(["--sha256", checksum])
    result = subprocess.run(args, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f"hx get exited {result.returncode} for {source}. Repeat the command to resume.")
    reply = json.loads(result.stdout)
    if not reply.get("ok") or (checksum and reply["data"]["sha256"] != checksum):
        raise ValueError(f"Invalid hx acknowledgement for {source}")


def _source(source, profile, project):
    if (profile is None) != (project is None):
        raise ValueError("Specify both --profile and --project for hx")
    if profile is None:
        path = Path(source).absolute()
        if ".." in path.parts or path.resolve(strict=True) != path:
            raise ValueError("Redirected local source")
        return path
    _name(profile)
    for path in (PurePosixPath(source), PurePosixPath(project)):
        if (path.is_absolute() or ".." in path.parts or "\\" in str(path)
                or ":" in str(path) or str(path).startswith("-")):
            raise ValueError("Use a project-relative hx path")
    return PurePosixPath(source)


def _metadata(source, profile, project, expected=None):
    if profile is None:
        return _regular(source).read_bytes()
    # No destination directories are created before the step identity is checked.
    temp = Path(tempfile.gettempdir()) / f"gsc-{secrets.token_hex(16)}.json"
    try:
        _hx_get(profile, project, source, temp, expected)
        return _regular(temp).read_bytes()
    finally:
        temp.unlink(missing_ok=True)


def _destination(dest):
    path = Path(dest).absolute()
    if ".." in path.parts or path.resolve() != path:
        raise ValueError("Redirected archive destination")
    return path


def archive_metadata(source, dest, *, profile=None, project=None):
    """Copy one historical JSON record verbatim, including quoted digest records."""
    source = _source(source, profile, project)
    path = _destination(dest)
    for candidate in (source, path):
        if not _name(candidate.name).endswith(".json") or candidate.name.lower() == RECEIPT:
            raise ValueError("Expected a JSON history record")
    raw = _metadata(source, profile, project)
    json.loads(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    _publish(path, data=raw)
    return path


def archive_step(source, dest, *, profile=None, project=None, manifest_sha256=None, expected_identity=None):
    """Use a local source, or give both hx profile and project for a Jupyter share."""
    root = _destination(dest)
    source = _source(source, profile, project)
    raw = _metadata(source / MANIFEST, profile, project, manifest_sha256)
    receipt, links = _receipt(raw, manifest_sha256, expected_identity)
    metadata = {MANIFEST: raw}
    for name, checksum in links.items():
        metadata[name] = _metadata(source / name, profile, project)
        if json.loads(metadata[name]) != checksum:
            raise ValueError(f"Invalid checkpoint {name}")
    run = root / receipt["model"] / receipt["run_id"]
    step = run / "seeds" / str(receipt["seed"]) / "steps" / f'{receipt["step"]:06d}'
    if step.resolve() != step or (profile is None and (step.is_relative_to(source) or source.is_relative_to(step))):
        raise ValueError("Invalid destination or overlapping source")
    step.mkdir(parents=True, exist_ok=True)
    marker = _regular(step / RECEIPT)
    published = marker.exists()
    if published and json.loads(marker.read_bytes()) != receipt:
        raise FileExistsError(f"Conflicting receipt at {marker}")
    for name, data in metadata.items():
        if published:
            if _regular(step / name).read_bytes() != data:
                raise FileExistsError(f"Conflicting metadata at {step / name}")
        else:
            _publish(step / name, data=data)
    files = [(item, _regular(step / item["path"])) for item in receipt["files"]]
    missing = sum(item["bytes"] for item, path in files if not path.exists())
    # hx validates the partial prefix and the actual free space per resumed file.
    if profile is not None:
        partial = sum(_regular(p).stat().st_size for p in step.glob(".hx-*.part"))
        missing = max(0, missing - partial)
    if missing > shutil.disk_usage(step).free:
        raise OSError(f"Insufficient local space for {missing} bytes at {step}")
    for item, path in files:
        if published or path.exists():
            _verify(path, item)
        elif profile is None:
            _publish(path, source=source / path.name, item=item)
        else:
            _hx_get(profile, project, source / path.name, path, item["sha256"])
            _verify(path, item)
    if not published:
        if any(_regular(step / name).read_bytes() != data for name, data in metadata.items()):
            raise ValueError("Archive metadata changed while copying files")
        _publish(marker, data=json.dumps(receipt, sort_keys=True, allow_nan=False).encode())
    return marker


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Local step folder or path relative to the hx project")
    parser.add_argument("--dest", required=True, help="Archive root, e.g. D:\\ScoreCentering-Archive\\EXP-003")
    parser.add_argument("--profile", help="Jupyter profile with the training volume mounted")
    parser.add_argument("--project", help="Project under the configured hx root. Use . for the root.")
    parser.add_argument("--manifest-sha256", help="Expected SHA-256 of the committed step manifest")
    print(archive_step(**vars(parser.parse_args())))
