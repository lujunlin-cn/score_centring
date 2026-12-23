"""Single seed on one two-card instance, with atomic per-question recovery."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter
import uuid

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from bindings import BUNDLE, STORE, IDS_SHA, bind, checked, questions


def file_hash(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or redirected evidence {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_release(pin):
    manifest = json.loads(checked(BUNDLE / "manifest.json", pin))
    for name, checksum in manifest["files"].items():
        checked(BUNDLE / name, checksum)
    if set(path.name for path in BUNDLE.glob("*.py")) != {
            name for name in manifest["files"] if name.endswith(".py")}:
        raise ValueError("Unexpected modules")
    return manifest


def engineering_prefix(trace, batches):
    """Use two real response positions per lane for the isolated VJP rehearsal."""
    from copy import deepcopy
    from gram11 import _hash
    from messages import digest
    small = deepcopy(trace)
    cropped = []
    for lane, (ids, raw, lengths) in enumerate(batches):
        n = min(2, len(ids))
        grad_lengths = [min(k, n) for k in lengths]
        chunk = raw[:n].contiguous().clone()
        info = small["normalization"][lane]
        info.update(lengths=grad_lengths, shape=list(chunk.shape), raw_sha256=_hash(chunk),
                    effective_sha256=_hash((chunk.double() / chunk.double().sum(-1, keepdim=True)).float()))
        for key in ("normalization_error", "rounding_error"):
            info[key] = info[key][:n]
        for j, length in enumerate(grad_lengths):
            item = small["outcomes"][2*lane + j]
            item["tokens"] = item["tokens"][:length]
            item["q_sha256"] = _hash(chunk[:length, j])
            item["token_sha256"] = digest(item["tokens"])
        cropped.append((ids[:n].clone(), chunk, grad_lengths))
    small["q_sha256"] = digest([o["q_sha256"] for o in small["outcomes"]])
    small["valid_tokens"] = sum(sum(b[2]) for b in cropped)
    small["engineering_prefix_only"] = True
    return small, cropped


def generate(seed, question, prompt, phase, folder, scratch):
    import torch
    import torch_npu
    import verl.utils.activation_offload
    from gram11 import _sampler_rows
    from inputs14 import _load_tokenizer, _verify_tokenizer, _render
    from runtime11 import draw, publish, release_sampler
    from sampler14 import model
    from worker11 import _verify_trace

    torch.npu.set_device(0)
    torch.use_deterministic_algorithms(True)
    tokenizer = _load_tokenizer()
    valid = _verify_tokenizer(tokenizer)
    if _render(tokenizer, valid, question) != prompt:
        raise ValueError("Prompt changed before sampling")
    sampler = model().requires_grad_(False).to("npu:0")
    trace, parts = draw(sampler, tokenizer, valid, question, prompt, seed, "probe")
    _verify_trace(trace, question, prompt, seed, "probe", tokenizer, valid, device="npu:0")
    batches = []
    for lane, (ids, normalized, lengths) in enumerate(parts):
        raw = _sampler_rows(normalized, lengths, trace["normalization"][lane],
                            trace["outcomes"][2*lane:2*lane+2])
        batches.append((ids, raw, lengths))
    release_sampler(sampler)
    if phase == "smoke":
        publish(folder / "engineering_trace.json", trace)
        trace, batches = engineering_prefix(trace, batches)
        if len(set(trace["rewards"])) == 1:
            raise ValueError("Engineering test needs true mixed rewards for gradient coverage")
    publish(folder / "trace.json", trace)
    torch.save(batches, scratch / "inputs.pt")


def encode_group(folder, scratch, seed, row, phase):
    import torch
    from messages import encode, positions, question_key, VOCAB
    from runtime11 import publish, read
    trace = read(folder / "trace.json")
    key = question_key("d14-" + phase, seed, row, trace)
    lengths = [len(o["tokens"]) for o in trace["outcomes"]]
    batches = torch.load(scratch / "inputs.pt", weights_only=True, mmap=True, map_location="cpu")
    audits, all_positions = [], []
    encode_s = write_s = 0.
    for lane, (_, raw, pair_lengths) in enumerate(batches):
        active, positions_in_group = positions(lengths, lane)
        all_positions.extend(positions_in_group.tolist())
        if pair_lengths != lengths[lane*2:lane*2+2]:
            raise ValueError("Input lengths disagree")
        before = perf_counter()
        packets, audit = encode(raw.numpy().reshape(-1, VOCAB)[active], positions_in_group, key)
        encode_s += perf_counter() - before
        before = perf_counter()
        root = folder / f"pair_{lane}"
        root.mkdir()
        for name, payload in packets.items():
            with (root / (name + ".bin")).open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        audits.append(audit)
        write_s += perf_counter() - before
    if sorted(all_positions) != list(range(trace["valid_tokens"])):
        raise ValueError("Missing or repeated valid positions")
    publish(folder / "packets.json", dict(key=key, lengths=lengths, pairs=audits))
    check_packets(folder)
    return trace, encode_s, write_s


def check_packets(folder):
    from messages import LABELS, WIDTHS, positions
    from runtime11 import read
    info = read(folder / "packets.json")
    if len(info["pairs"]) != 4:
        raise ValueError("Missing width-two pairs")
    for lane, audit in enumerate(info["pairs"]):
        block = folder / f"pair_{lane}"
        _, offsets = positions(info["lengths"], lane)
        if set(audit["wire_sha256"]) != set(LABELS[1:9]) or offsets.tolist() != audit["positions"]:
            raise ValueError("Missing or mismatched packets")
        for name, checksum in audit["wire_sha256"].items():
            path = block / (name + ".bin")
            if (path.stat().st_size != len(offsets) * WIDTHS[name.split(".")[0]]
                    or file_hash(path) != checksum):
                raise ValueError("Message failed byte count or digest validation")


def validate_row(folder, identity, question, index):
    from messages import LABELS, question_key
    from runtime11 import read
    from stats import validate_gram
    row = read(folder / "row.json")
    trace = read(folder / "trace.json")
    packets = read(folder / "packets.json")
    key = question_key("d14-" + identity["phase"], identity["seed"], question, trace)
    if (file_hash(folder / "row.json") != read(folder / "seal.json")
            or row["trace_sha256"] != file_hash(folder / "trace.json")
            or row["packets_sha256"] != file_hash(folder / "packets.json")
            or row["identity_sha256"] != file_hash(folder.parent / "identity.json")
            or row["semantic_id"] != question["semantic_id"] or trace["semantic_id"] != row["semantic_id"]
            or row["index"] != index or row["split_index"] != question["split_index"]
            or row["seed"] != identity["seed"] or row["phase"] != identity["phase"]
            or tuple(row["labels"]) != LABELS or row["rewards"] != trace["rewards"]
            or row["valid_tokens"] != trace["valid_tokens"] or packets["key"] != key):
        raise ValueError(f"Group binding failed at {folder}")
    check_packets(folder)
    validate_gram(row["gram"], len(set(row["rewards"])) > 1)
    return row


def process_group(root, identity, question, prompt, index, replay=False):
    import subprocess
    from engine import paired
    from messages import LABELS
    from runtime11 import publish, read
    from stats import validate_gram
    seed, phase = identity["seed"], identity["phase"]
    end = root / f"group_{index:03d}"
    start = perf_counter()
    print("BEGIN", phase, seed, index, "replay", replay, flush=True)
    with tempfile.TemporaryDirectory(prefix="d14-", dir="/tmp") as temp:
        scratch = Path(temp)
        folder = scratch / "replay" if replay else root / f".pending-{index:03d}-{uuid.uuid4().hex}"
        folder.mkdir()
        publish(scratch / "request.json", dict(seed=seed, question=question, prompt=prompt,
                                               phase=phase, folder=str(folder)))
        subprocess.run([sys.executable, "-IBu", str(Path(__file__)), "--release", identity["release"],
                        "--draw", str(scratch)], check=True)
        sample_s = perf_counter() - start
        trace, encode_s, serialization_s = encode_group(folder, scratch, seed, question, phase)
        if replay:
            for name in ("trace.json", "packets.json"):
                if file_hash(folder / name) != file_hash(end / name):
                    raise ValueError("Recovery boundary changed during replay")
            return
        print("ENCODED", seed, index, trace["valid_tokens"], trace["rewards"], flush=True)
        paired(folder, scratch)
        gram = read(scratch / "gram.json")
        workers = [read(scratch / f"rank_{rank}.json") for rank in (0, 1)]
        n = trace["valid_tokens"]
        for worker in workers:
            if (worker["signature"] != workers[0]["signature"]
                    or sum(p["checked"] for p in worker["parity"]) != n
                    or any(not p["passed"] or p["max_error"] > 2e-6 for p in worker["parity"])):
                raise ArithmeticError("Learner or probability checks failed")
        validate_gram(gram, len(set(trace["rewards"])) > 1)
        cost = {key: sum(w[key] for w in workers) for key in ("decode_s", "backward_s", "gram_s")}
        cost.update(sample_s=sample_s, encode_s=encode_s, serialization_s=serialization_s,
                    elapsed_s=perf_counter()-start, wire_bytes=1328*n, oracle_bytes=144*n,
                    conditional_resamples=23*n, auxiliary_draws=6*n, full_row_equivalent_bytes=607744*n,
                    both_replicas_resamples=46*n, both_replicas_draws=12*n,
                    audit_replica_bytes=24*n, audit_json_bytes=(folder/"packets.json").stat().st_size)
        row = dict(seed=seed, phase=phase, index=index, split_index=question["split_index"],
                   identity_sha256=file_hash(root / "identity.json"), semantic_id=question["semantic_id"],
                   trace_sha256=file_hash(folder / "trace.json"), packets_sha256=file_hash(folder / "packets.json"),
                   valid_tokens=n, rewards=trace["rewards"], labels=LABELS, gram=gram, workers=workers, cost=cost)
        publish(folder / "row.json", row)
        publish(folder / "seal.json", file_hash(folder / "row.json"))
        validate_row(folder, identity, question, index)
        folder.rename(end)
        print("SEALED", seed, index, cost["elapsed_s"], flush=True)


def run(args, manifest):
    import torch
    import torch_npu
    import inputs14
    from messages import LABELS, SEEDS, digest
    from runtime11 import publish
    seed = args.seed
    if seed not in SEEDS or torch.npu.device_count() != 2:
        raise ValueError("A seed requires two visible NPUs and a frozen seed number")
    phase = "smoke" if args.smoke else "confirmation"
    output = STORE / "ckpt/exp003-v05-d14a" / phase / args.run / str(seed)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("VALIDATING", phase, seed, flush=True)
        model_hash = digest(inputs14._hash_model())
        if model_hash != "ac9b0ab101227bae581ffc422e462418b832db680e94d194deb99110ff9c870b":
            raise ValueError("Wrong model or tokenizer digest")
        tokenizer = inputs14._load_tokenizer()
        valid = inputs14._verify_tokenizer(tokenizer)
        selected = questions(seed, args.smoke)
        prompts = [inputs14._render(tokenizer, valid, row) for row in selected]
        identity = dict(protocol="EXP-003/v0.5", model="Qwen3-14B", seed=seed, run=args.run,
                        phase=phase, updates=0, source="official-initial", model_sha256=model_hash,
                        release=args.release, git_sha=manifest["commit"], questions=[q["semantic_id"] for q in selected],
                        prompts=digest(prompts), split=IDS_SHA if not args.smoke else "engineering", labels=list(LABELS))
        publish(output / "identity.json", identity)
        publish(output / f"attempt_{uuid.uuid4().hex}.json",
                dict(at=datetime.now(timezone.utc).isoformat(), host=platform.node(), command=sys.argv,
                     devices=[torch.npu.get_device_name(i) for i in range(2)],
                     torch=str(torch.__version__), npu=str(torch_npu.__version__), image="rlinfra V4"))
        rows = []
        for i, question in enumerate(selected):
            existing = output / f"group_{i:03d}"
            if not existing.exists():
                break
            rows.append(validate_row(existing, identity, question, i))
        if len(list(output.glob("group_*"))) != len(rows):
            raise ValueError("Noncontiguous evidence")
        if rows:
            i = len(rows)-1
            process_group(output, identity, selected[i], prompts[i], i, replay=True)
        for i in range(len(rows), len(selected)):
            process_group(output, identity, selected[i], prompts[i], i)
            rows.append(validate_row(output / f"group_{i:03d}", identity, selected[i], i))
        if not any(sum(r["rewards"]) for r in rows):
            raise ValueError("All-zero seed")
        publish(output / "complete.json", dict(
            seed=seed, phase=phase, groups=len(rows), identity_sha256=file_hash(output / "identity.json"),
            rows=[file_hash(output / f"group_{i:03d}/row.json") for i in range(len(rows))]))
        print("D14 COMPLETE", phase, seed, len(rows), flush=True)


def main():
    import re
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--release", required=True)
    parser.add_argument("--run", default="run-001")
    parser.add_argument("--draw", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"run-[0-9]{3}", args.run):
        parser.error("Invalid run directory")
    manifest = verify_release(args.release)
    bind()
    if args.draw:
        request = json.loads((args.draw / "request.json").read_bytes())
        request["folder"] = Path(request["folder"])
        generate(**request, scratch=args.draw)
    else:
        run(args, manifest)


if __name__ == "__main__":
    main()
