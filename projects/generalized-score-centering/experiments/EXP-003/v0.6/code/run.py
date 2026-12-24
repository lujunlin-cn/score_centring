"""Execute and seal the EXP-003 v0.6 fixed-trajectory risk-curve measurement."""
import argparse
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
from time import perf_counter
import uuid

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bindings import BUNDLE, IDS_SHA, MODEL_SHA, STORE, bind, checked, digest, file_hash, questions

V05_ROOT = STORE / "ckpt/exp003-v05-d14a/confirmation/run-001"
RUN_ROOT = STORE / "ckpt/exp003-v06-nested"
SEEDS = (2026121401, 2026121402, 2026121403)
PARAMETERS = 14_768_307_200
TENSOR_COUNT = 443
SOURCE_HASHES = {
    2026121401: "ec14ecfb57e966b185b4bad08a03deeb077fc956847033f49b9b20aa08f37c2e",
    2026121402: "153ca6d13adfafab652e083bed2492be00542aa64918c98bfd385d239368d9e9",
    2026121403: "9cfa96c78d2dafdf851bd7459d3824aa3fbaafc610d82b7439d9240daf0c2690",
}
SOURCE_RELEASE = "c9d84b9466032befe1c726d89ed01c3e7b62d1a653546d5169eb4a327172b494"
TOKENIZER_SHA = "90a2903e36317f2a873560235218be86367fa0ed4209f53096b6d59325fed333"
OUTPUTS = {"metrics.csv", "screening_results.csv", "costs.csv", "bootstrap.csv", "report.md"}


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode()


def publish(path, value):
    """Publish an immutable JSON receipt using a same-filesystem hard link."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json_bytes(value)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Immutable receipt differs: {path}")
        return
    pending = path.with_name(path.name + "." + uuid.uuid4().hex + ".pending")
    with pending.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(pending, path)
    pending.unlink()


def write_json_atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + "." + uuid.uuid4().hex + ".pending")
    with pending.open("xb") as stream:
        stream.write(json_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)


def verify_release(pin):
    raw = checked(BUNDLE / "manifest.json", pin)
    manifest = json.loads(raw)
    for name, expected in manifest["files"].items():
        checked(BUNDLE / name, expected)
    actual = {path.name for path in BUNDLE.iterdir() if path.is_file() and path.name != "manifest.json"}
    if actual != set(manifest["files"]):
        raise ValueError("Release directory contains unexpected or missing files")
    return manifest


def derive_nested(trace, batches, packet_receipt, packed_wire):
    from messages import positions
    from nested_messages import nested_histograms

    prefixes, supports, counts, stream_hashes, audits, packed_lanes = [], [], [], [], [], []
    lengths = [len(outcome["tokens"]) for outcome in trace["outcomes"]]
    for lane, (ids, raw, pair_lengths) in enumerate(batches):
        active, global_positions = positions(lengths, lane)
        if pair_lengths != lengths[2*lane:2*lane+2]:
            raise ValueError("Replayed input lengths disagree with the trace")
        selected_raw = raw.numpy().reshape(-1, raw.shape[-1])[active]
        result = nested_histograms(selected_raw, global_positions,
                                   packet_receipt["key"], packed_wire[lane])
        prefix, support, count, stream, audit, packed = result
        if audit != packet_receipt["pairs"][lane]:
            raise ValueError("Sampler rows, original packets or auxiliary RNG changed")
        prefixes.append(prefix)
        supports.append(support)
        counts.append(count)
        stream_hashes.append(stream)
        audits.append(audit)
        packed_lanes.append(packed)
    return dict(prefixes=prefixes, supports=supports, counts=counts,
                stream_hashes=stream_hashes, audits=audits, packed=packed_lanes)


def nested_digest(data):
    return digest(dict(stream_hashes=data["stream_hashes"],
                       prefix_sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in data["prefixes"]],
                       support_sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in data["supports"]],
                       count_sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in data["counts"]],
                       packet_sha256=[{name: hashlib.sha256(payload).hexdigest()
                                       for name, payload in sorted(lane.items())}
                                      for lane in data["packed"]]))


def save_nested(path, data):
    import numpy as np
    values = {}
    for lane in range(4):
        values[f"prefixes_{lane}"] = data["prefixes"][lane]
        values[f"supports_{lane}"] = data["supports"][lane]
        values[f"counts_{lane}"] = data["counts"][lane]
    np.savez_compressed(path, **values)


def save_conditional_packets(folder, data):
    for lane, packets in enumerate(data["packed"]):
        target = folder / "conditional_messages" / f"pair_{lane}"
        target.mkdir(parents=True, exist_ok=True)
        for name, payload in packets.items():
            with (target / f"{name}.bin").open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())


def summarize_gram(raw, mixed):
    """Validate the complete 15-direction Gram and compute exact risk identities."""
    import numpy as np
    from nested_messages import METHODS, PREFIXES

    if np.asarray(raw).dtype.kind not in "iuf":
        raise ValueError("Gram contains non-numeric values")
    gram = np.asarray(raw, dtype=np.float64)
    if gram.shape != (15, 15) or not np.isfinite(gram).all():
        raise ValueError("Expected a finite 15 by 15 full-parameter Gram")
    if np.max(np.abs(gram - gram.T)) > 1e-9 * max(1.0, float(np.max(np.abs(gram)))):
        raise ValueError("Gram is not symmetric within the frozen numeric tolerance")
    diagonal = np.diag(gram)
    if np.any(diagonal < 0):
        raise ValueError("Negative gradient energy")
    if not mixed:
        if np.any(gram != 0):
            raise ValueError("Constant-reward group must have an all-zero Gram")
    elif diagonal[0] <= 0:
        raise ValueError("Mixed-reward group has zero L0 energy")
    nonzero = diagonal > 0
    if np.any(gram[~nonzero, :] != 0) or np.any(gram[:, ~nonzero] != 0):
        raise ValueError("A zero gradient has a nonzero Gram row")
    if np.any(nonzero):
        scale = np.sqrt(diagonal[nonzero])
        correlation = gram[np.ix_(nonzero, nonzero)] / scale[:, None] / scale[None, :]
        if (np.max(np.abs(correlation - correlation.T)) > 1e-9
                or np.linalg.eigvalsh((correlation + correlation.T) / 2)[0] < -1e-9):
            raise ValueError("Gram is materially indefinite")

    exact = np.asarray([[Fraction(float(value)) for value in row] for row in gram], dtype=object)
    exact = (exact + exact.T) / 2
    for i in range(len(METHODS)):
        for j in range(i):
            if exact[i, i] + exact[j, j] < 2 * exact[i, j]:
                raise ValueError("Negative squared distance")
    base = METHODS.index("L0")
    result = {"risk": {}, "within": {}, "cross": {}, "identity_residual": {},
              "B": None, "ratios": {}, "deviation": {}}
    for method in ("MC6", "C1", "C2", "C5", "C11", "C23", "U"):
        indices = [i for i, name in enumerate(METHODS) if name.startswith(method + ".")]
        result["risk"][method] = float(sum(
            (exact[i, i] + exact[base, base] - 2 * exact[i, base] for i in indices),
            Fraction(0)) / len(indices))
    ui = [METHODS.index("U.0"), METHODS.index("U.1")]
    result["B"] = result["risk"]["U"]
    for prefix, m in zip(("MC6", "C1", "C2", "C5", "C11", "C23"), PREFIXES, strict=True):
        within, cross, residuals = [], [], []
        for replica in (0, 1):
            c = METHODS.index(f"MC6.{replica}") if prefix == "MC6" else METHODS.index(f"C{m}.{replica}")
            u = ui[replica]
            # <C-U, U-G0> = <C,U> - <C,G0> - ||U||^2 + <U,G0>.
            w = exact[c, c] + exact[u, u] - 2 * exact[c, u]
            cross_term = exact[c, u] - exact[c, base] - exact[u, u] + exact[u, base]
            total = exact[c, c] + exact[base, base] - 2 * exact[c, base]
            conditional = exact[u, u] + exact[base, base] - 2 * exact[u, base]
            residual = total - conditional - w - 2 * cross_term
            if w < 0 or conditional < 0 or total < 0 or residual != 0:
                raise ValueError("Exact conditional-risk decomposition failed")
            within.append(w)
            cross.append(cross_term)
            residuals.append(residual)
        w_value = float(sum(within, Fraction(0)) / 2)
        result["within"][str(m)] = w_value
        result["cross"][str(m)] = float(sum(cross, Fraction(0)) / 2)
        result["identity_residual"][str(m)] = float(sum(residuals, Fraction(0)))
        if m == 0:
            result["W0"] = w_value
    for m in PREFIXES:
        numerator = result["within"][str(m)]
        result["ratios"][str(m)] = numerator / result["W0"] if result["W0"] > 0 else None
        result["deviation"][str(m)] = (
            result["ratios"][str(m)] - 1 / (m + 1)
            if result["ratios"][str(m)] is not None else None)
    return result




def read(path):
    return json.loads(path.read_bytes())


def source_block(seed):
    root = V05_ROOT / str(seed)
    seal = json.loads(checked(root / "complete.json", SOURCE_HASHES[seed]))
    source = json.loads(checked(root / "identity.json", seal["identity_sha256"]))
    selected = questions(seed)
    if (seal["groups"] != 24 or len(seal["rows"]) != 24 or seal["seed"] != seed
            or source["protocol"] != "EXP-003/v0.5" or source["phase"] != "confirmation"
            or source["seed"] != seed or source["release"] != SOURCE_RELEASE
            or source["updates"] != 0 or source["split"] != IDS_SHA
            or source["model_sha256"] != MODEL_SHA or source["run"] != "run-001"
            or source["questions"] != [q["semantic_id"] for q in selected]):
        raise ValueError("Wrong source identity or allocation")
    return source, seal, selected


def source_row(seed, index, block):
    from source05 import validate_row

    source, seal, selected = block
    folder = V05_ROOT / str(seed) / f"group_{index:03d}"
    if file_hash(folder / "row.json") != seal["rows"][index]:
        raise ValueError("Source row hash differs from the frozen parent seal")
    row = validate_row(folder, source, selected[index], index)
    trace = read(folder / "trace.json")
    packets = read(folder / "packets.json")
    lengths = [len(o["tokens"]) for o in trace["outcomes"]]
    if (len(lengths) != 8 or sum(lengths) != row["valid_tokens"]
            or packets["lengths"] != lengths or len(row["rewards"]) != 8):
        raise ValueError("Missing or mismatched responses")
    return folder, row, trace, packets


def identity_for(seed, block, release, commit, run, phase, indices):
    from nested_messages import METHODS

    source, _, selected = block
    return dict(protocol="EXP-003/v0.6", seed=seed, run=run, phase=phase,
                release=release, commit=commit, updates=0, model="Qwen3-14B",
                model_sha256=MODEL_SHA, tokenizer_sha256=TOKENIZER_SHA,
                v05_release=SOURCE_RELEASE, v05_complete_sha256=SOURCE_HASHES[seed],
                full_split_sha256=IDS_SHA, prompts=source["prompts"], indices=indices,
                question_ids=[selected[i]["semantic_id"] for i in indices],
                labels=list(METHODS), parameter_count=PARAMETERS, tensor_count=TENSOR_COUNT)


def verify_workers(workers, trace):
    from engine import partition
    from nested_messages import METHODS

    if len(workers) != 2:
        raise ValueError("Missing rank")
    mixed = len(set(trace["rewards"])) > 1
    lengths = [len(item["tokens"]) for item in trace["outcomes"]]
    checks = [sum(lengths[i:i + 2]) for i in range(0, 8, 2)]
    for rank, worker in enumerate(workers):
        labels = [METHODS[i] for i in partition(len(METHODS))[rank]]
        if (worker["rank"] != rank or worker["directions"] != labels
                or worker["vjp_count"] != (16 * len(labels) if mixed else 0)
                or worker["tensor_count"] != TENSOR_COUNT or worker["parameter_count"] != PARAMETERS
                or not re.fullmatch("[0-9a-f]{64}", worker["signature"])
                or worker["signature"] != workers[0]["signature"]
                or [p["checked"] for p in worker["parity"]] != checks
                or any(p["passed"] is not True or p["mode"] != "same_weights"
                       or not 0 <= p["max_error"] <= 2e-6 for p in worker["parity"])):
            raise ArithmeticError(f"Gradient coverage or probability gate failed on rank {rank}")


def load_packets(folder, receipt):
    return [{name: checked(folder / f"pair_{lane}/{name}.bin", pin)
             for name, pin in audit["wire_sha256"].items()}
            for lane, audit in enumerate(receipt["pairs"])]


def prepare(folder, scratch, identity, question, trace, receipt, source):
    """Recreate the frozen q rows in a separate process so the VJP has both NPUs."""
    import torch
    from runtime11 import publish as save
    from source05 import encode_group

    start = perf_counter()
    request = dict(seed=identity["seed"], question=question, prompt=trace["prompt"],
                   phase="confirmation", folder=str(folder))
    save(scratch / "request.json", request)
    subprocess.run([sys.executable, "-IBu", str(Path(__file__).resolve()),
                    "--release", identity["release"], "--draw", str(scratch)],
                   check=True, timeout=3600)
    sample_s = perf_counter() - start
    if file_hash(folder / "trace.json") != file_hash(source / "trace.json"):
        raise ValueError("Replay changed a response, grade, RNG or sampler row")
    _, encode_s, write_s = encode_group(folder, scratch, identity["seed"], question, "confirmation")
    if file_hash(folder / "packets.json") != file_hash(source / "packets.json"):
        raise ValueError("Re-encoded packets or auxiliary RNG differ from v0.5")
    batches = torch.load(scratch / "inputs.pt", weights_only=True, mmap=True, map_location="cpu")
    before = perf_counter()
    nested = derive_nested(trace, batches, receipt, load_packets(source, receipt))
    encode_s += perf_counter() - before
    before = perf_counter()
    save_nested(folder / "nested.npz", nested)
    save_conditional_packets(folder, nested)
    return nested, dict(sample_s=sample_s, encode_s=encode_s,
                        serialization_s=write_s + perf_counter() - before)


def verify_group(folder, identity, index, block):
    from nested_messages import METHODS, PREFIXES
    from source05 import check_packets

    seed = identity["seed"]
    _, source, trace, receipt = source_row(seed, index, block)
    record = json.loads(checked(folder / "group.json", read(folder / "seal.json")))
    mixed = len(set(trace["rewards"])) > 1
    expected = dict(status="COMPLETE", index=index, seed=seed, phase=identity["phase"],
                    semantic_id=source["semantic_id"], split_index=source["split_index"],
                    original_row_sha256=block[1]["rows"][index],
                    identity_sha256=hashlib.sha256(json_bytes(identity)).hexdigest(),
                    valid_tokens=source["valid_tokens"], rewards=source["rewards"],
                    mixed_rewards=mixed, labels=list(METHODS))
    if (any(record.get(k) != value for k, value in expected.items())
            or file_hash(folder / "trace.json") != source["trace_sha256"]
            or file_hash(folder / "packets.json") != source["packets_sha256"]
            or file_hash(folder / "nested.npz") != record["nested_file_sha256"]):
        raise ValueError("Group identity, evidence or trace mismatch")
    check_packets(folder)
    for lane, audit in enumerate(receipt["pairs"]):
        root = folder / "conditional_messages" / f"pair_{lane}"
        expected_names = {f"C{m}.{r}" for m in PREFIXES[1:] for r in (0, 1)}
        pins = record["conditional_packet_sha256"][lane]
        if set(pins) != expected_names or {p.stem for p in root.glob("*.bin")} != expected_names:
            raise ValueError("Missing or unexpected conditional packets")
        for name, pin in pins.items():
            payload = checked(root / f"{name}.bin", pin)
            if (len(payload) != audit["rows"] * 12
                    or (name.startswith("C23.") and pin != audit["wire_sha256"][name])):
                raise ValueError("Conditional packet width or final prefix changed")
    verify_workers(record["workers"], trace)
    if record["summary"] != summarize_gram(record["gram"], mixed):
        raise ValueError("Derived statistics disagree with sealed Gram")
    return record


def measure(root, identity, index, block, boundary=None):
    from engine import paired
    from nested_messages import METHODS

    seed = identity["seed"]
    source, original, trace, receipt = source_row(seed, index, block)
    start = perf_counter()
    print("BEGIN", identity["phase"], seed, index, "boundary", boundary is not None, flush=True)
    with tempfile.TemporaryDirectory(prefix="nested-", dir="/tmp") as temp:
        scratch = Path(temp)
        folder = scratch / "boundary" if boundary else root / f".pending-{index:03d}-{uuid.uuid4().hex}"
        folder.mkdir()
        nested, cost = prepare(folder, scratch, identity, block[2][index], trace, receipt, source)
        stream = nested_digest(nested)
        if boundary:
            if stream != boundary["nested_stream_sha256"]:
                raise ValueError("Changed nested stream at the recovery boundary")
            print("BOUNDARY_REPLAYED", seed, index, flush=True)
            return
        print("REPLAY_VERIFIED", seed, index, trace["valid_tokens"], stream, flush=True)
        paired(folder, scratch)
        workers = [read(scratch / f"rank_{rank}.json") for rank in (0, 1)]
        verify_workers(workers, trace)
        gram = read(scratch / "gram.json")
    mixed = len(set(trace["rewards"])) > 1
    summary = summarize_gram(gram, mixed)
    n = trace["valid_tokens"]
    cost.update({name: sum(w[name] for w in workers) for name in ("decode_s", "backward_s", "gram_s")})
    cost.update(elapsed_s=perf_counter() - start, trajectory_positions=n,
                auxiliary_draws=12*n, conditional_redraws=46*n,
                bytes_per_method_replica_token=12, wire_bytes=6*2*12*n,
                new_prefix_bytes=4*2*12*n, oracle_bytes=144*n,
                full_row_equivalent_bytes=607744*n, peak_hbm_bytes=max(w["peak_hbm_bytes"] for w in workers))
    record = dict(status="COMPLETE", phase=identity["phase"], seed=seed, index=index,
                  semantic_id=original["semantic_id"], split_index=original["split_index"],
                  original_row_sha256=block[1]["rows"][index],
                  identity_sha256=file_hash(root / "identity.json"),
                  nested_stream_sha256=stream, nested_file_sha256=file_hash(folder / "nested.npz"),
                  conditional_packet_sha256=[{name: hashlib.sha256(data).hexdigest()
                                              for name, data in lane.items()} for lane in nested["packed"]],
                  labels=list(METHODS), workers=workers, gram=gram, summary=summary,
                  mixed_rewards=mixed, rewards=trace["rewards"], valid_tokens=n, cost=cost)
    publish(folder / "group.json", record)
    publish(folder / "seal.json", file_hash(folder / "group.json"))
    verify_group(folder, identity, index, block)
    folder.rename(root / f"group_{index:03d}")
    print("GROUP_SEALED", seed, index, round(cost["elapsed_s"], 2), flush=True)


def now():
    return datetime.now(timezone.utc).isoformat()


def load_prefix(root, identity, block):
    indices = identity["indices"]
    existing = sorted(root.glob("group_*"))
    if [p.name for p in existing] != [f"group_{i:03d}" for i in indices[:len(existing)]]:
        raise ValueError("Noncontiguous completed prefix")
    return [verify_group(path, identity, i, block) for path, i in zip(existing, indices)]


def seed_seal(root, identity, rows):
    indices = identity["indices"]
    if (len(rows) != len(indices) or [row["index"] for row in rows] != indices
            or not any(sum(row["rewards"]) for row in rows)):
        raise ValueError("Incomplete or all-zero seed")
    return dict(seed=identity["seed"], phase=identity["phase"], groups=len(indices),
                identity_sha256=file_hash(root / "identity.json"),
                rows=[file_hash(root / f"group_{i:03d}/group.json") for i in indices])


def load_completed(parent, run, release, commit):
    by_seed = {}
    for seed in SEEDS:
        root = parent / str(seed)
        block = source_block(seed)
        identity = identity_for(seed, block, release, commit, run, "confirmation", list(range(24)))
        if read(root / "identity.json") != identity:
            raise ValueError("Wrong seed, run, phase or release")
        rows = load_prefix(root, identity, block)
        if read(root / "complete.json") != seed_seal(root, identity, rows):
            raise ValueError("Completion seal differs from verified rows")
        by_seed[seed] = rows
    return by_seed


def finalize_all(parent, run, release, commit):
    """Each finishing seed checks once under a shared lock. The last one publishes."""
    import fcntl
    from analysis06 import write_analysis

    (parent / "figures").mkdir(exist_ok=True)
    with (parent / "finalize.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        seals = {str(s): file_hash(parent / str(s) / "complete.json")
                 for s in SEEDS if (parent / str(s) / "complete.json").is_file()}
        if len(seals) < 3:
            return dict(state="WAITING_FOR_SEEDS", sealed=sorted(seals))
        by_seed = load_completed(parent, run, release, commit)
        manifest = parent / "run_manifest.json"
        if not manifest.exists():
            staging = parent / f".analysis-{uuid.uuid4().hex}"
            receipt = write_analysis(staging, by_seed)
            if (set(receipt["files"]) != OUTPUTS or receipt["bootstrap_shape"] != [5000, 3, 24]
                    or receipt["bootstrap_seed"] != 20261224 or receipt["state"] != "COMPLETE"):
                raise ValueError("Missing output or wrong bootstrap parameters")
            for name, pin in receipt["files"].items():
                target = parent / name
                if target.exists():
                    checked(target, pin)
                else:
                    (staging / name).rename(target)
            publish(manifest, dict(receipt, run=run, release=release, commit=commit,
                                   seed_complete_sha256=seals, completed_at=now(), updates=0,
                                   groups=72, responses=576, directions=15, audit="PENDING"))
        receipt = read(manifest)
        if (receipt["state"] != "COMPLETE" or receipt["seed_complete_sha256"] != seals
                or receipt["release"] != release or receipt["commit"] != commit
                or receipt["run"] != run or set(receipt["files"]) != OUTPUTS
                or receipt["bootstrap_shape"] != [5000, 3, 24] or receipt["bootstrap_seed"] != 20261224):
            raise ValueError("Aggregate identity or output set changed")
        for name, pin in receipt["files"].items():
            checked(parent / name, pin)
        result = dict(state="COMPLETE", manifest_sha256=file_hash(manifest), groups=72,
                      seeds=3, bootstrap_draws=5000)
        publish(parent / "complete.json", result)
        return result


def validate_device(block):
    import torch
    import torch_npu
    import inputs14

    devices = [torch.npu.get_device_name(i) for i in range(torch.npu.device_count())]
    if devices != ["Ascend910B2", "Ascend910B2"]:
        raise ValueError(f"Expected two Ascend 910B2s, saw {devices}")
    hashes = inputs14._hash_model()
    if (digest(hashes) != MODEL_SHA
            or digest({name: hashes[name] for name in inputs14.TOKENIZER_FILES}) != TOKENIZER_SHA):
        raise ValueError("Model or tokenizer changed")
    tok = inputs14._load_tokenizer()
    valid = inputs14._verify_tokenizer(tok)
    prompts = [inputs14._render(tok, valid, row) for row in block[2]]
    if digest(prompts) != block[0]["prompts"]:
        raise ValueError("Rendered prompts differ from v0.5")
    return dict(devices=devices, torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
                image="rlinfra V4", visible=os.environ.get("ASCEND_VISIBLE_DEVICES"))


def execute(root, args, manifest, attempt):
    seed = args.seed
    phase = "smoke" if args.smoke else "confirmation"
    indices = [3] if args.smoke else list(range(24))
    block = source_block(seed)
    identity = identity_for(seed, block, args.release, manifest["commit"], args.run, phase, indices)
    publish(root / "identity.json", identity)
    print("VALIDATING", phase, seed, flush=True)
    environment = validate_device(block)
    publish(root / f"attempt_{attempt}.json", dict(at=now(), host=platform.node(), command=sys.argv,
                                                  release=args.release, **environment))
    rows = load_prefix(root, identity, block)
    seal_path = root / ("smoke_receipt.json" if args.smoke else "complete.json")
    if seal_path.exists():
        if read(seal_path) != seed_seal(root, identity, rows):
            raise ValueError("Sealed seed identity mismatch")
    else:
        if rows:
            measure(root, identity, rows[-1]["index"], block, boundary=rows[-1])
        for index in indices[len(rows):]:
            write_json_atomic(root / "progress.json", dict(state="IN_PROGRESS", seed=seed, attempt=attempt,
                              completed=len(rows), total=len(indices), current_group=index, updated_at=now()))
            measure(root, identity, index, block)
            rows.append(verify_group(root / f"group_{index:03d}", identity, index, block))
        rows = load_prefix(root, identity, block)
        if args.smoke:
            measure(root, identity, indices[-1], block, boundary=rows[-1])
        if args.smoke and not rows[0]["mixed_rewards"]:
            raise ValueError("Smoke must exercise all fifteen VJPs")
        publish(seal_path, seed_seal(root, identity, rows))
    state = "SMOKE_COMPLETE" if args.smoke else "SEED_COMPLETE"
    result = dict(state=state, seed=seed, groups=len(rows), seal_sha256=file_hash(seal_path))
    print(state, json.dumps(result), flush=True)
    if not args.smoke:
        result["aggregate"] = finalize_all(root.parent, args.run, args.release, manifest["commit"])
        print("FINALIZATION", json.dumps(result["aggregate"]), flush=True)
    return result


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--run", default="run-001")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--draw", type=Path)
    mode.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"run-[0-9]{3}", args.run):
        parser.error("Expected run-NNN")
    if not args.draw and not args.finalize and args.seed is None:
        parser.error("Expected a frozen seed")
    if args.smoke and args.seed != SEEDS[0]:
        parser.error("Smoke is fixed to S1 group 003")
    manifest = verify_release(args.release)
    bind()
    if args.draw:
        from source05 import generate
        request = read(args.draw / "request.json")
        request["folder"] = Path(request["folder"])
        generate(**request, scratch=args.draw)
        return
    if args.finalize:
        result = finalize_all(RUN_ROOT / args.run, args.run, args.release, manifest["commit"])
        print("FINALIZATION", json.dumps(result), flush=True)
        if result["state"] != "COMPLETE":
            raise SystemExit(3)
        return
    parent = RUN_ROOT / "smoke" if args.smoke else RUN_ROOT
    root = parent / args.run / str(args.seed)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempt = uuid.uuid4().hex
        try:
            if (root / "integrity_failure.json").exists():
                raise ValueError("A previous integrity failure requires investigation")
            write_json_atomic(root / "progress.json", dict(state="VALIDATING", seed=args.seed,
                                                          attempt=attempt, updated_at=now()))
            result = execute(root, args, manifest, attempt)
        except BaseException as exc:
            failure = dict(state="FAILED", error_type=type(exc).__name__, error=str(exc),
                           attempt=attempt, seed=args.seed, updated_at=now())
            if isinstance(exc, (ValueError, ArithmeticError)) and not (root / "integrity_failure.json").exists():
                publish(root / "integrity_failure.json", failure)
            write_json_atomic(root / "progress.json", failure)
            raise
        write_json_atomic(root / "progress.json", dict(result, attempt=attempt, updated_at=now()))


if __name__ == "__main__":
    main()
