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
import shutil
import sys
import tempfile
from time import perf_counter
import uuid

try:
    import fcntl
except ImportError:
    fcntl = None

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bindings import BUNDLE, MODEL_SHA, STORE, bind, checked, digest, file_hash, questions

V05_ROOT = STORE / "ckpt/exp003-v05-d14a/confirmation/run-001"
RUN_ROOT = STORE / "ckpt/exp003-v06-nested/run-001"
SEEDS = (2026121401, 2026121402, 2026121403)
PARAMETERS = 14_768_307_200
TENSOR_COUNT = 443
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 20261224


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


def write_text_atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + "." + uuid.uuid4().hex + ".pending")
    with pending.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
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


def verify_original_row(seed, index, question, model_hash):
    """Verify the immutable v0.5 source row and every packet used by this test."""
    from messages import LABELS, WIDTHS, question_key

    root = V05_ROOT / str(seed)
    identity = json.loads(checked(root / "identity.json", file_hash(root / "identity.json")))
    complete = json.loads(checked(root / "complete.json", file_hash(root / "complete.json")))
    if (identity.get("protocol") != "EXP-003/v0.5" or identity.get("seed") != seed
            or identity.get("model_sha256") != model_hash or complete.get("seed") != seed
            or complete.get("phase") != "confirmation" or complete.get("groups") != 24
            or len(complete.get("rows", [])) != 24
            or complete.get("identity_sha256") != file_hash(root / "identity.json")):
        raise ValueError("Incomplete or mismatched v0.5 source seal")
    folder = root / f"group_{index:03d}"
    row_path = folder / "row.json"
    trace_path = folder / "trace.json"
    packets_path = folder / "packets.json"
    row = json.loads(row_path.read_bytes())
    trace = json.loads(trace_path.read_bytes())
    packet_receipt = json.loads(packets_path.read_bytes())
    if (file_hash(row_path) != complete["rows"][index]
            or row.get("identity_sha256") != file_hash(root / "identity.json")
            or row.get("seed") != seed or row.get("index") != index
            or row.get("split_index") != question["split_index"]
            or row.get("semantic_id") != question["semantic_id"]
            or row.get("phase") != "confirmation"
            or row.get("trace_sha256") != file_hash(trace_path)
            or row.get("packets_sha256") != file_hash(packets_path)
            or trace.get("semantic_id") != question["semantic_id"]
            or trace.get("rewards") != row.get("rewards")
            or trace.get("valid_tokens") != row.get("valid_tokens")
            or tuple(row.get("labels", [])) != LABELS):
        raise ValueError(f"Source row binding failed for seed {seed}, group {index}")
    key = question_key("d14-confirmation", seed, question, trace)
    if packet_receipt.get("key") != key or len(packet_receipt.get("pairs", [])) != 4:
        raise ValueError("Original packet key or pair count changed")
    packed_wire = {}
    for lane, audit in enumerate(packet_receipt["pairs"]):
        folder_lane = folder / f"pair_{lane}"
        expected_names = set(LABELS[1:9])
        if set(audit.get("wire_sha256", {})) != expected_names:
            raise ValueError("Original message set is incomplete")
        packed_wire[lane] = {}
        for name, expected in audit["wire_sha256"].items():
            path = folder_lane / f"{name}.bin"
            if (path.stat().st_size != len(audit["positions"]) * WIDTHS[name.split(".")[0]]
                    or file_hash(path) != expected):
                raise ValueError(f"Original packet failed its seal: {path.name}")
            packed_wire[lane][name] = path.read_bytes()
    return row, trace, packet_receipt, packed_wire, folder


def recreate_inputs(seed, question, expected_trace):
    """Replay the pinned v0.5 response draw and recover detached FP32 sampler rows."""
    import torch
    from gram11 import _sampler_rows
    from inputs14 import _load_tokenizer, _render, _verify_tokenizer
    from runtime11 import draw, release_sampler
    from sampler14 import model
    from worker11 import _verify_trace

    torch.npu.set_device(0)
    torch.use_deterministic_algorithms(True)
    tokenizer = _load_tokenizer()
    valid = _verify_tokenizer(tokenizer)
    prompt = _render(tokenizer, valid, question)
    if prompt != expected_trace["prompt"]:
        raise ValueError("Rendered prompt differs from frozen v0.5 trace")
    sampler = model().requires_grad_(False).to("npu:0")
    trace, parts = draw(sampler, tokenizer, valid, question, prompt, seed, "probe")
    _verify_trace(trace, question, prompt, seed, "probe", tokenizer, valid, device="npu:0")
    if trace != expected_trace:
        raise ValueError("Replayed response trace differs from the sealed v0.5 trace")
    batches = []
    for lane, (ids, normalized, lengths) in enumerate(parts):
        raw = _sampler_rows(normalized, lengths, trace["normalization"][lane],
                            trace["outcomes"][2*lane:2*lane+2])
        batches.append((ids, raw, lengths))
    release_sampler(sampler)
    return trace, batches


def smoke_question():
    raw = checked(BUNDLE / "author_smoke.jsonl",
                  "89abaa2500fd3ad088b41af183afda9547348cb6ef3dd1842c573437627f2fd2")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 1:
        raise ValueError("The frozen engineering split must contain one question")
    return dict(rows[0], interface="tags", split_index=0, split="author_smoke")


def engineering_prefix(trace, batches):
    """Crop a fresh smoke rollout to two positions per response and preserve hashes."""
    from copy import deepcopy
    from gram11 import _hash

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
        cropped.append((ids[:n].clone(), chunk, grad_lengths))
    small["valid_tokens"] = sum(sum(item[2]) for item in cropped)
    small["engineering_prefix_only"] = True
    return small, cropped


def smoke_packets(trace, batches, seed):
    from messages import encode, positions, question_key, VOCAB
    from nested_messages import nested_histograms

    key = question_key("d14-v06-smoke", seed, smoke_question(), trace)
    pairs, selected_raw, selected_positions = [], [], []
    lengths = [len(item["tokens"]) for item in trace["outcomes"]]
    for lane, (_, raw, pair_lengths) in enumerate(batches):
        active, positions_in_group = positions(lengths, lane)
        rows = raw.numpy().reshape(-1, VOCAB)[active]
        packets, audit = encode(rows, positions_in_group, key)
        pairs.append((packets, audit))
        selected_raw.append(rows)
        selected_positions.append(positions_in_group)
        if pair_lengths != lengths[2*lane:2*lane+2]:
            raise ValueError("Smoke lengths disagree")
    nested = []
    for (packets, audit), rows, offsets in zip(pairs, selected_raw, selected_positions, strict=True):
        nested.append(nested_histograms(rows, offsets, key, packets))
    return key, pairs, nested


def run_smoke(args, manifest):
    import torch
    from gram11 import _sampler_rows
    from inputs14 import _load_tokenizer, _render, _verify_tokenizer
    from messages import digest as message_digest
    from runtime11 import draw, release_sampler
    from sampler14 import model
    from worker11 import _verify_trace
    from engine import paired

    if torch.npu.device_count() != 2:
        raise RuntimeError("Smoke requires two visible 910B2 devices")
    model_hash = message_digest(__import__("inputs14")._hash_model())
    if model_hash != MODEL_SHA:
        raise ValueError("Smoke model or tokenizer digest differs from the v0.5 freeze")
    tokenizer = _load_tokenizer()
    valid = _verify_tokenizer(tokenizer)
    question = smoke_question()
    prompt = _render(tokenizer, valid, question)
    torch.npu.set_device(0)
    torch.use_deterministic_algorithms(True)
    sampler = model().requires_grad_(False).to("npu:0")
    trace, parts = draw(sampler, tokenizer, valid, question, prompt, args.seed, "probe")
    _verify_trace(trace, question, prompt, args.seed, "probe", tokenizer, valid, device="npu:0")
    batches = []
    for lane, (ids, normalized, lengths) in enumerate(parts):
        raw = _sampler_rows(normalized, lengths, trace["normalization"][lane],
                            trace["outcomes"][2*lane:2*lane+2])
        batches.append((ids, raw, lengths))
    release_sampler(sampler)
    trace, batches = engineering_prefix(trace, batches)
    if len(set(trace["rewards"])) == 1:
        raise ValueError("Smoke rollout has constant rewards")
    key, pairs, nested_results = smoke_packets(trace, batches, args.seed)
    root = RUN_ROOT / "smoke" / args.run / str(args.seed)
    root.mkdir(parents=True, exist_ok=True)
    pending = root / f"attempt_{uuid.uuid4().hex}"
    pending.mkdir()
    write_json_atomic(pending / "progress.json", dict(seed=args.seed, state="IN_PROGRESS",
                      stage="full_parameter_smoke", updated_at=datetime.now(timezone.utc).isoformat()))
    write_json_atomic(pending / "trace.json", trace)
    write_json_atomic(pending / "packets.json", dict(key=key, pairs=[audit for _, audit in pairs]))
    torch.save(batches, pending / "inputs.pt")
    for lane, (packets, _) in enumerate(pairs):
        target = pending / f"pair_{lane}"
        target.mkdir()
        for name, payload in packets.items():
            (target / f"{name}.bin").write_bytes(payload)
    nested = dict(prefixes=[item[0] for item in nested_results],
                  supports=[item[1] for item in nested_results],
                  counts=[item[2] for item in nested_results])
    save_nested(pending / "nested.npz", nested)
    for lane, item in enumerate(nested_results):
        target = pending / "conditional_messages" / f"pair_{lane}"
        target.mkdir(parents=True)
        for name, payload in item[5].items():
            (target / f"{name}.bin").write_bytes(payload)
    with tempfile.TemporaryDirectory(prefix="exp003-v06-smoke-") as temporary:
        scratch = Path(temporary)
        shutil.copyfile(pending / "inputs.pt", scratch / "inputs.pt")
        shutil.copyfile(pending / "nested.npz", scratch / "nested.npz")
        paired(pending, scratch)
        gram = json.loads((scratch / "gram.json").read_bytes())
        worker_records = [json.loads((scratch / f"rank_{rank}.json").read_bytes()) for rank in (0, 1)]
    if any(sum(item.get("checked", 0) for item in worker["parity"]) != trace["valid_tokens"]
           for worker in worker_records):
        raise ArithmeticError("Smoke probability gate did not cover all positions")
    summary = summarize_gram(gram, True)
    receipt = dict(protocol="EXP-003/v0.6", state="SMOKE_COMPLETE", seed=args.seed,
                   model_sha256=model_hash, directions=15, parameter_count=PARAMETERS,
                   tensor_count=TENSOR_COUNT, valid_tokens=trace["valid_tokens"],
                   gram=gram, summary=summary,
                   worker_records=worker_records,
                   trace_sha256=file_hash(pending / "trace.json"),
                   packets_sha256=file_hash(pending / "packets.json"),
                   completed_at=datetime.now(timezone.utc).isoformat())
    write_json_atomic(pending / "smoke_receipt.json", receipt)
    write_json_atomic(root / "progress.json", dict(seed=args.seed, state="SMOKE_COMPLETE",
                      receipt_sha256=file_hash(pending / "smoke_receipt.json"),
                      updated_at=datetime.now(timezone.utc).isoformat()))
    print("SMOKE_COMPLETE", json.dumps({"seed": args.seed, "directions": 15,
          "parameters": PARAMETERS, "valid_tokens": trace["valid_tokens"]}, sort_keys=True), flush=True)


def derive_nested(trace, batches, packet_receipt, packed_wire):
    from messages import positions
    from nested_messages import nested_histograms

    prefixes, supports, counts, stream_hashes, audits, packed_lanes = [], [], [], [], [], []
    response_ids, raw_rows, active_rows = [], [], []
    lengths = [len(outcome["tokens"]) for outcome in trace["outcomes"]]
    for lane, (ids, raw, pair_lengths) in enumerate(batches):
        active, global_positions = positions(lengths, lane)
        if pair_lengths != lengths[2*lane:2*lane+2]:
            raise ValueError("Replayed input lengths disagree with the trace")
        selected_ids = ids.numpy().reshape(-1)[active]
        selected_raw = raw.numpy().reshape(-1, raw.shape[-1])[active]
        result = nested_histograms(selected_raw, global_positions,
                                   packet_receipt["key"], packed_wire[lane])
        prefix, support, count, stream, audit, packed = result
        prefixes.append(prefix)
        supports.append(support)
        counts.append(count)
        stream_hashes.append(stream)
        audits.append(audit)
        packed_lanes.append(packed)
        response_ids.append(selected_ids)
        raw_rows.append(selected_raw)
        active_rows.append(active)
    return dict(prefixes=prefixes, supports=supports, counts=counts,
                stream_hashes=stream_hashes, audits=audits, actions=response_ids,
                raw_rows=raw_rows, active=active_rows, packed=packed_lanes)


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

    gram = np.asarray(raw, dtype=np.float64)
    if gram.shape != (15, 15) or not np.isfinite(gram).all():
        raise ValueError("Expected a finite 15 by 15 full-parameter Gram")
    if np.max(np.abs(gram - gram.T)) > 1e-9 * max(1.0, float(np.max(np.abs(gram)))):
        raise ValueError("Gram is not symmetric within the frozen numeric tolerance")
    gram = (gram + gram.T) / 2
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
        if np.linalg.eigvalsh((correlation + correlation.T) / 2)[0] < -1e-9:
            raise ValueError("Gram is materially indefinite")

    exact = np.asarray([[Fraction(float(value)) for value in row] for row in gram], dtype=object)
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


def copy_original_messages(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for lane in range(4):
        shutil.copytree(source / f"pair_{lane}", destination / f"pair_{lane}")


def verify_group(folder, identity, question, model_hash):
    from messages import LABELS
    from nested_messages import METHODS

    record_path = folder / "group.json"
    record = json.loads(record_path.read_bytes())
    group_identity = json.loads((folder / "identity.json").read_bytes())
    identity_path = (folder.parent.parent / "identity.json"
                     if folder.parent.name == "attempts" else folder.parent / "identity.json")
    conditional_hashes = []
    expected_conditional = {f"C{m}.{replica}" for m in (1, 2, 5, 11, 23)
                            for replica in (0, 1)}
    for lane in range(4):
        conditional = folder / "conditional_messages" / f"pair_{lane}"
        lane_hashes = {path.stem: file_hash(path) for path in sorted(conditional.glob("*.bin"))}
        if set(lane_hashes) != expected_conditional:
            raise ValueError(f"Conditional packet set is incomplete for {folder}, lane {lane}")
        conditional_hashes.append(lane_hashes)
    packet_receipt = json.loads((folder / "packets.json").read_bytes())
    original_packet_match = len(packet_receipt.get("pairs", [])) == 4
    if original_packet_match:
        for lane, audit in enumerate(packet_receipt["pairs"]):
            conditional = folder / "conditional_messages" / f"pair_{lane}"
            expected_bytes = len(audit.get("positions", [])) * 12
            if any((conditional / f"C{m}.{replica}.bin").stat().st_size != expected_bytes
                   for m in (1, 2, 5, 11, 23) for replica in (0, 1)):
                original_packet_match = False
            for name, expected in audit.get("wire_sha256", {}).items():
                path = folder / f"pair_{lane}" / f"{name}.bin"
                original_packet_match = original_packet_match and path.is_file() and file_hash(path) == expected
    if (file_hash(record_path) != json.loads((folder / "seal.json").read_bytes())
            or record.get("status") != "COMPLETE"
            or record.get("seed") != identity["seed"]
            or record.get("semantic_id") != question["semantic_id"]
            or record.get("index") != question["index"]
            or record.get("identity_sha256") != file_hash(identity_path)
            or group_identity.get("identity_sha256") != file_hash(identity_path)
            or record.get("original_row_sha256") != question["original_row_sha256"]
            or group_identity.get("nested_stream_sha256") != record.get("nested_stream_sha256")
            or record.get("source_complete_sha256") != file_hash(
                V05_ROOT / str(identity["seed"]) / "complete.json")
            or group_identity.get("source_row_sha256") != question["original_row_sha256"]
            or record.get("trace_sha256") != file_hash(folder / "trace.json")
            or record.get("packets_sha256") != file_hash(folder / "packets.json")
            or not original_packet_match
            or packet_receipt.get("pairs", [{}])[0].get("wire_sha256", {}).keys()
               != set(LABELS[1:9])
            or record.get("labels") != list(METHODS)
            or record.get("parameter_count") != PARAMETERS
            or record.get("tensor_count") != TENSOR_COUNT
            or record.get("model_sha256") != model_hash
            or record.get("directions") != 15
            or file_hash(folder / "nested.npz") != record.get("nested_file_sha256")
            or record.get("conditional_packet_sha256") != conditional_hashes):
        raise ValueError(f"New group seal mismatch: {folder}")
    summary = summarize_gram(record["gram"], bool(record["mixed_rewards"]))
    for key in ("risk", "within", "cross", "identity_residual", "B", "ratios", "deviation"):
        if summary[key] != record["summary"][key]:
            raise ValueError(f"Derived summary mismatch for {key}: {folder}")
    return record


def run_group(root, identity, seed, index, question, model_hash):
    import numpy as np
    import torch
    from nested_messages import METHODS

    destination = root / f"group_{index:03d}"
    original_question = dict(question, index=index)
    row, trace, packet_receipt, packed_wire, source = verify_original_row(
        seed, question["split_index"] - (905 + SEEDS.index(seed) * 24), question, model_hash)
    if destination.exists():
        original_question["original_row_sha256"] = file_hash(source / "row.json")
        return verify_group(destination, identity, original_question, model_hash)

    attempt_root = root / "attempts"
    attempt_root.mkdir(parents=True, exist_ok=True)
    pending = attempt_root / f"group_{index:03d}_{uuid.uuid4().hex}"
    pending.mkdir()
    started = perf_counter()
    write_json_atomic(pending / "progress.json", dict(seed=seed, index=index,
                      status="IN_PROGRESS", stage="trajectory_replay",
                      started_at=datetime.now(timezone.utc).isoformat()))
    replayed_trace, batches = recreate_inputs(seed, question, trace)
    nested = derive_nested(replayed_trace, batches, packet_receipt, packed_wire)
    nested_file = pending / "nested.npz"
    save_nested(nested_file, nested)
    save_conditional_packets(pending, nested)
    shutil.copyfile(source / "trace.json", pending / "trace.json")
    shutil.copyfile(source / "packets.json", pending / "packets.json")
    copy_original_messages(source, pending)
    original_hash = file_hash(source / "row.json")
    original_question["original_row_sha256"] = original_hash
    with tempfile.TemporaryDirectory(prefix="exp003-v06-") as temp:
        scratch = Path(temp)
        torch.save(batches, scratch / "inputs.pt")
        np.savez_compressed(scratch / "nested.npz", **{
            f"{name}_{lane}": nested[field][lane]
            for lane in range(4)
            for field, name in (("prefixes", "prefixes"), ("supports", "supports"), ("counts", "counts"))
        })
        from engine import paired
        paired(pending, scratch)
        gram = json.loads((scratch / "gram.json").read_bytes())
        worker_records = [json.loads((scratch / f"rank_{rank}.json").read_bytes()) for rank in (0, 1)]
    n_tokens = int(sum(len(outcome["tokens"]) for outcome in trace["outcomes"]))
    parity = [proof for worker in worker_records for proof in worker["parity"]]
    if (any(sum(item.get("checked", 0) for item in worker["parity"]) != n_tokens
            for worker in worker_records)
            or any(not item.get("passed") or item.get("max_error", float("inf")) > 2e-6
                   for item in parity)
            or worker_records[0]["signature"] != worker_records[1]["signature"]
            or any(item.get("parameter_count") != PARAMETERS for item in worker_records)):
        raise ArithmeticError("Same-weight or complete-parameter gate failed")
    mixed = len(set(trace["rewards"])) > 1
    summary = summarize_gram(gram, mixed)
    cost = {
        key: sum(float(worker.get(key, 0.0)) for worker in worker_records)
        for key in ("decode_s", "backward_s", "gram_s")
    }
    cost.update(
        elapsed_s=perf_counter() - started,
        trajectory_positions=n_tokens,
        conditional_redraws=23 * n_tokens * 2,
        auxiliary_draws=6 * n_tokens * 2,
        added_nested_message_bytes=5 * 12 * n_tokens * 2,
        peak_hbm_bytes=max(int(worker.get("peak_hbm_bytes", 0)) for worker in worker_records),
    )
    record = dict(
        protocol="EXP-003/v0.6", status="COMPLETE", seed=seed, index=index,
        semantic_id=question["semantic_id"], split_index=question["split_index"],
        original_row_sha256=original_hash, source_complete_sha256=file_hash(source.parent / "complete.json"),
        identity_sha256=file_hash(root / "identity.json"),
        trace_sha256=file_hash(pending / "trace.json"), packets_sha256=file_hash(pending / "packets.json"),
        nested_stream_sha256=nested_digest(nested), nested_file_sha256=file_hash(nested_file),
        nested_audits=nested["audits"],
        conditional_packet_sha256=[{name: hashlib.sha256(payload).hexdigest()
                                    for name, payload in sorted(lane.items())}
                                   for lane in nested["packed"]],
        labels=list(METHODS), directions=len(METHODS),
        parameter_count=PARAMETERS, tensor_count=TENSOR_COUNT, model_sha256=model_hash,
        mixed_rewards=mixed, rewards=trace["rewards"], valid_tokens=n_tokens,
        gram=gram, summary=summary, cost=cost,
        forward_signature=worker_records[0]["signature"], parity=parity,
    )
    write_json_atomic(pending / "identity.json", dict(identity_sha256=file_hash(root / "identity.json"),
                      source_row_sha256=original_hash, nested_stream_sha256=record["nested_stream_sha256"]))
    publish(pending / "group.json", record)
    publish(pending / "seal.json", file_hash(pending / "group.json"))
    verify_group(pending, identity, original_question, model_hash)
    pending.rename(destination)
    print("GROUP_SEALED", seed, index, round(cost["elapsed_s"], 3), flush=True)
    return record


def verify_resume_boundary(root, identity, seed, selected, model_hash):
    completed = []
    for index, question in enumerate(selected):
        path = root / f"group_{index:03d}"
        if not path.exists():
            break
        original = dict(question, index=index,
                        original_row_sha256=file_hash(V05_ROOT / str(seed) / f"group_{index:03d}/row.json"))
        completed.append(verify_group(path, identity, original, model_hash))
    if len(completed) != len(list(root.glob("group_*"))):
        raise ValueError("Noncontiguous or unexpected completed group set")
    if completed:
        index = len(completed) - 1
        row, trace, packet_receipt, packed_wire, _ = verify_original_row(seed, index, selected[index], model_hash)
        replay_trace, batches = recreate_inputs(seed, selected[index], trace)
        replayed = derive_nested(replay_trace, batches, packet_receipt, packed_wire)
        if nested_digest(replayed) != completed[-1]["nested_stream_sha256"]:
            raise ValueError("Nested RNG resume-boundary replay mismatch")
        print("RESUME_BOUNDARY_REPLAYED", seed, index, flush=True)
    return len(completed)


def initialize_seed(seed, run_id, release_sha, commit_sha, model_hash, prompts):
    from messages import IDS_SHA

    source = V05_ROOT / str(seed)
    identity = dict(
        protocol="EXP-003/v0.6", phase="nested-risk-curve", run=run_id,
        source_protocol="EXP-003/v0.5", v05_release="c9d84b9466032befe1c726d89ed01c3e7b62d1a653546d5169eb4a327172b494",
        v05_complete_sha256=file_hash(source / "complete.json"), model="Qwen3-14B",
        model_sha256=model_hash, release=release_sha, commit=commit_sha, updates=0,
        seed=seed, question_ids=[item["semantic_id"] for item in questions(seed)],
        question_ids_sha256=digest([item["semantic_id"] for item in questions(seed)]),
        full_split_sha256=IDS_SHA, prompt_sha256=digest(prompts),
        parameter_count=PARAMETERS, tensor_count=TENSOR_COUNT, directions=15,
    )
    if not source.joinpath("complete.json").is_file():
        raise ValueError(f"Missing v0.5 source seal for seed {seed}")
    return identity


def run_seed(args, manifest):
    import torch
    import torch_npu
    from inputs14 import _hash_model, _load_tokenizer, _render, _verify_tokenizer
    from messages import digest as message_digest

    if args.seed not in SEEDS:
        raise ValueError("Unknown frozen seed")
    if torch.npu.device_count() != 2:
        raise RuntimeError(f"Expected two visible 910B2 NPUs, saw {torch.npu.device_count()}")
    if args.smoke:
        run_smoke(args, manifest)
        return
    model_hash = message_digest(_hash_model())
    if model_hash != MODEL_SHA:
        raise ValueError("Physical 14B model or tokenizer digest differs from v0.5")
    tokenizer = _load_tokenizer()
    valid = _verify_tokenizer(tokenizer)
    selected = questions(args.seed)
    prompts = [_render(tokenizer, valid, item) for item in selected]
    identity = initialize_seed(args.seed, args.run, args.release, manifest["commit"],
                               model_hash, prompts)
    root = RUN_ROOT / str(args.run) / str(args.seed)
    if args.smoke:
        root = RUN_ROOT / "smoke" / str(args.run) / str(args.seed)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / "run.lock"
    with lock_path.open("a+b") as lock:
        if fcntl is None:
            raise RuntimeError("The experiment runner requires Linux file locking")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(root / "identity.json", identity)
        attempt_id = uuid.uuid4().hex
        publish(root / f"attempt_{attempt_id}.json", dict(
            started_at=datetime.now(timezone.utc).isoformat(), host=platform.node(),
            command=sys.argv, image="rlinfra V4", devices=[torch.npu.get_device_name(i) for i in range(2)],
            visible_devices=os.environ.get("ASCEND_VISIBLE_DEVICES"),
            device_count=torch.npu.device_count(),
            torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
            release=args.release, commit=manifest["commit"], model_sha256=model_hash,
        ))
        if args.smoke:
            if args.group_index is None or not 0 <= args.group_index < 24:
                raise ValueError("Smoke requires an original group index in [0, 23]")
            indices = [args.group_index]
            completed = 0
        else:
            if args.group_index is not None:
                raise ValueError("group-index is available only with --smoke")
            completed = verify_resume_boundary(root, identity, args.seed, selected, model_hash)
            indices = range(completed, 24)
        for index in indices:
            write_json_atomic(root / "progress.json", dict(
                seed=args.seed, completed=(index if not args.smoke else 0), total=24,
                current_group=index, state="IN_PROGRESS",
                updated_at=datetime.now(timezone.utc).isoformat(),
            ))
            run_group(root, identity, args.seed, index, selected[index], model_hash)
            if not args.smoke:
                write_json_atomic(root / "progress.json", dict(
                    seed=args.seed, completed=index + 1, total=24, current_group=None,
                    state="IN_PROGRESS", updated_at=datetime.now(timezone.utc).isoformat(),
                ))
        if args.smoke:
            write_json_atomic(root / "progress.json", dict(seed=args.seed, completed=1,
                              total=24, group_index=args.group_index, state="SMOKE_COMPLETE",
                              updated_at=datetime.now(timezone.utc).isoformat()))
            print("SMOKE_COMPLETE", json.dumps(dict(seed=args.seed, group=args.group_index,
                  directions=15, parameters=PARAMETERS), sort_keys=True), flush=True)
            return
        for index in range(24):
            verify_group(root / f"group_{index:03d}", identity,
                         dict(selected[index], index=index,
                              original_row_sha256=file_hash(V05_ROOT / str(args.seed)
                                                           / f"group_{index:03d}/row.json")),
                         model_hash)
        complete = dict(seed=args.seed, groups=24,
                        identity_sha256=file_hash(root / "identity.json"),
                        rows=[file_hash(root / f"group_{i:03d}/group.json") for i in range(24)])
        publish(root / "complete.json", complete)
        write_json_atomic(root / "progress.json", dict(seed=args.seed, completed=24,
                          total=24, state="COMPLETE", complete_sha256=file_hash(root / "complete.json"),
                          updated_at=datetime.now(timezone.utc).isoformat()))
        print("SEED_COMPLETE", args.seed, file_hash(root / "complete.json"), flush=True)
    final = finalize_all(args.run)
    print("FINALIZATION", json.dumps(final, sort_keys=True), flush=True)


def row_metrics(record):
    values = {}
    for method, risk in record["summary"]["risk"].items():
        values[f"R_{method}"] = risk
    values["B"] = record["summary"]["B"]
    for m in (0, 1, 2, 5, 11, 23):
        values[f"W_{m}"] = record["summary"]["within"][str(m)]
        values[f"cross_{m}"] = record["summary"]["cross"][str(m)]
    return values


def risk_reductions(risks):
    """Return relative total-risk reductions against the paired six-draw method."""
    baseline = risks["R_MC6"]
    return {f"reduction_C{m}_vs_MC6": (
        1 - risks[f"R_C{m}"] / baseline if baseline > 0 else None)
        for m in (1, 2, 5, 11, 23)}


def finalize_all(run_id):
    """Validate all sealed seeds, delegate statistics, and publish one manifest."""
    root = RUN_ROOT / run_id
    if any(not (root / str(seed) / "complete.json").is_file() for seed in SEEDS):
        return dict(state="WAITING_FOR_SEEDS", completed=[seed for seed in SEEDS
                    if (root / str(seed) / "complete.json").is_file()])
    if fcntl is None:
        raise RuntimeError("The finalizer requires Linux file locking")
    with (root / "finalize.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = root / "run_manifest.json"
        if existing.is_file():
            manifest = json.loads(existing.read_bytes())
            if manifest.get("state") == "COMPLETE":
                return dict(state="COMPLETE", manifest_sha256=file_hash(existing))
        by_seed = {}
        for seed in SEEDS:
            seed_root = root / str(seed)
            selected = questions(seed)
            identity = json.loads((seed_root / "identity.json").read_bytes())
            complete = json.loads((seed_root / "complete.json").read_bytes())
            expected_rows = [file_hash(seed_root / f"group_{i:03d}/group.json")
                             for i in range(24)]
            if (complete.get("seed") != seed or complete.get("groups") != 24
                    or complete.get("identity_sha256") != file_hash(seed_root / "identity.json")
                    or complete.get("rows") != expected_rows):
                raise ValueError(f"Seed completion seal failed for {seed}")
            by_seed[seed] = [verify_group(
                seed_root / f"group_{i:03d}", identity,
                dict(selected[i], index=i,
                     original_row_sha256=file_hash(V05_ROOT / str(seed)
                                                  / f"group_{i:03d}/row.json")),
                identity["model_sha256"])
                for i in range(24)]
        analysis_path = Path(__file__).resolve().with_name("analysis06.py")
        import importlib.util
        spec = importlib.util.spec_from_file_location("exp003_v06_analysis", analysis_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("Cannot load independent v0.6 analysis module")
        analysis = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(analysis)
        receipt = analysis.write_analysis(root, by_seed)
        manifest = dict(receipt,
                        seed_complete_sha256={str(seed): file_hash(root / str(seed) / "complete.json")
                                              for seed in SEEDS},
                        completed_at=datetime.now(timezone.utc).isoformat())
        write_json_atomic(root / "run_manifest.json", manifest)
        return dict(state="COMPLETE", manifest_sha256=file_hash(root / "run_manifest.json"))

def build_report(point, pooled, manifest, by_seed):
    from nested_messages import PREFIXES
    lines = [
        "# EXP-003 v0.6 Nested Conditional-Resampling Risk Curve",
        "", "**Computational status: COMPLETE**", "",
        "This report uses the frozen 14B parameter point and all 72 v0.5 question groups. "
        "It measures full-parameter gradient reconstruction risk on fixed trajectories, with zero model updates.",
        "", "## Paired risk estimates", "",
        "| Quantity | Equal-seed estimate |",
        "|---|---:|",
    ]
    for name in sorted(pooled):
        lines.append(f"| `{name}` | {pooled[name]:.10g} |")
    lines.extend(["", "## Conditional residual profile", "",
                  "| Conditional redraws m | W_m | W_m / W_0 | Reference 1/(m+1) | Difference |",
                  "|---:|---:|---:|---:|---:|"])
    for m in PREFIXES:
        numerator = pooled[f"W_{m}"]
        ratio = pooled.get(f"ratio_{m}")
        target = 1 / (m + 1)
        delta = ratio - target if ratio is not None else None
        lines.append(f"| {m} | {numerator:.10g} | "
                     f"{ratio:.10g} | {target:.10g} | {delta:.10g} |" if ratio is not None else
                     f"| {m} | {numerator:.10g} | undefined | {target:.10g} | undefined |")
    lines.extend(["", "The profile is descriptive. The frozen protocol defines no equivalence margin, "
                  "so overlap with 1/(m+1) is not an equivalence test.", "",
                  "## Frozen caveats", "",
                  "- The v0.5 observed `W_C23/W_MC6` ratio was 4.4802%, above the ideal 1/24 reference. "
                  "This experiment reports the nested profile and does not assign a cause without evidence.",
                  "- Top-32 and Top-128 remain separate same-weight numerical/information controls. "
                  "The primary message comparison is MC6 versus C23 at equal 12-byte payload.",
                  "- The BF16/FP32 precision receipt covers one engineering prompt and 16 positions. "
                  "It is not an end-to-end error bound for this 72-question measurement.",
                  "- These results concern a fixed 14B parameter point and fixed trajectories. "
                  "They do not measure training benefit or model-scale trends.", "",
                  "## Execution seal", "",
                  f"Bootstrap: {manifest['bootstrap_draws']} paired draws, PCG64 seed {manifest['bootstrap_seed']}, "
                  f"shape {manifest['bootstrap_shape']}.",
                  f"Bootstrap file SHA-256: `{manifest.get('bootstrap_sha256', '')}`.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, help="SHA-256 of this release manifest.json")
    parser.add_argument("--run", default="run-001")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--group-index", type=int)
    args = parser.parse_args()
    if not re.fullmatch(r"run-[0-9]{3}", args.run):
        parser.error("--run must use run-NNN")
    manifest = verify_release(args.release)
    if args.smoke and args.group_index is None:
        parser.error("--smoke requires --group-index")
    if not args.smoke and args.group_index is not None:
        parser.error("--group-index is available only with --smoke")
    try:
        bind()
        run_seed(args, manifest)
    except BaseException as error:
        root = (RUN_ROOT / "smoke" / args.run / str(args.seed)
                if args.smoke else RUN_ROOT / args.run / str(args.seed))
        if root.is_dir():
            write_json_atomic(root / "progress.json", dict(
                seed=args.seed, state="FAILED", error_type=type(error).__name__,
                error=str(error), failed_at=datetime.now(timezone.utc).isoformat(),
            ))
        raise


if __name__ == "__main__":
    main()
