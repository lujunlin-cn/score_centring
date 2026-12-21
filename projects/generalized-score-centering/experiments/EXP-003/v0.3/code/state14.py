"""Atomic, A-only Qwen3-14B checkpoints at the first step and four milestones."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
import shutil
import tempfile

import torch

from checkpoints import digest, encoded, file_hash, publish, read, regular, sync_dir, writer
from inputs14 import SEEDS, digest as trace_digest, train_keys
import learner_state
from model_layout import inspect_layout


MILESTONES = (8, 16, 24, 32)
SAVE_STEPS = (1, *MILESTONES)
SHARDS = tuple(f"A_{rank:03d}.pt" for rank in range(4))
FILES = {"binding.json", "checkpoint.json", "seal.json", *SHARDS}


def _is_sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _stream_states(traces, step):
    """Validate the versioned width-two sampler's 32 keyed NPU generators."""
    if not isinstance(traces, list) or len(traces) != 8:
        raise ValueError("Expected eight rollout groups")
    candidates = set(SEEDS)
    states = []
    for index, trace in enumerate(traces):
        sid = trace["semantic_id"]
        keys = trace["seeds"]
        parts = trace["normalization"]
        streams = trace["rng"]["streams"]
        if (trace["step"] != step or trace["position"] != 8 * (step - 1) + index
                or not _is_sha(sid) or trace["width"] != 2
                or not isinstance(streams, list) or len(streams) != 4 or len(parts) != 4):
            raise ValueError("Wrong checkpoint cursor or RNG stream count")
        candidates = {seed for seed in candidates if keys == train_keys(seed, sid)}
        if not candidates:
            raise ValueError("Changed sampler RNG keys")
        for key, part, stream in zip(keys, parts, streams, strict=True):
            lengths = part["lengths"]
            if len(lengths) != 2 or any(type(n) is not int or not 1 <= n <= 1024 for n in lengths):
                raise ValueError("Invalid sampler microbatch lengths")
            # This NPU runtime returns a little-endian seed and offset, 16 bytes
            # in total. Keep its actual final offset, never a hash or step ID.
            initial = key.to_bytes(8, "little").hex()
            end = stream["end"]
            if (stream["device"] != "npu:0" or stream["seed"] != key
                    or stream["draws"] != 16 * ((max(lengths) + 15) // 16)
                    or stream["start"] != initial + "0" * 16 or not isinstance(end, str)
                    or not re.fullmatch(initial + "[a-f0-9]{16}", end) or end == stream["start"]):
                raise ValueError("Invalid NPU generator receipt")
            states.append(end)
    if len(set(states)) != 32 or len(candidates) != 1:
        raise ValueError("Inconsistent sampler RNG streams")
    return candidates.pop(), states


@lru_cache(maxsize=1)
def _expected_layout():
    # Built on the meta device. Only the 443 ordered global keys and shapes enter
    # this digest, including each stage's exact start and stop.
    return inspect_layout("14B", len(SHARDS))


def _binding(identity, step, history, traces):
    if (type(step) is not int or step not in SAVE_STEPS or not _is_sha(identity)
            or not isinstance(history, list) or len(history) != step
            or not all(map(_is_sha, history))):
        raise ValueError("Invalid checkpoint step, execution identity or update history")
    try:
        seed, states = _stream_states(traces, step)
    except (TypeError, KeyError, AttributeError) as error:
        raise ValueError("Malformed sampler receipt") from error
    layout = _expected_layout()
    context = dict(schema=1, protocol="EXP-003/v0.3", arm="A", step=step,
                   seed=seed, identity=identity, history=list(history),
                   trace_sha256=trace_digest(traces), rng_streams=states,
                   layout_sha256=layout["layout_sha256"], parameters=layout["parameters"],
                   tensors=layout["tensors"], stages=len(SHARDS))
    return dict(context, binding=digest(context))


def _validate_layout(layouts):
    if digest(layouts) != _expected_layout()["layout_sha256"]:
        raise ValueError("Changed global parameter names, shapes or stage assignment")


def _sgd(master):
    return torch.optim.SGD(master.values(), lr=0.01, momentum=0, weight_decay=0, foreach=False)


def _record(directory, rank):
    item = _expected_layout()["shards"][rank]
    path = directory / SHARDS[rank]
    return dict(stage=rank, path=path.name, numel=item["stop"] - item["start"],
                tensors=item["tensors"], bytes=regular(path), sha256=file_hash(path))


def _directory(path):
    path = Path(path).absolute()
    if path.resolve() != path:
        raise ValueError("Redirected checkpoint directory")
    return path


def save_checkpoint(folder: Path, shards: dict, identity: str, step: int,
                    history: list[str], traces: list[dict]) -> dict:
    """Seal a complete four-shard update before publishing the directory."""
    folder = _directory(folder)
    context = _binding(identity, step, history, traces)
    if (not isinstance(shards, dict) or any(type(k) is not int for k in shards)
            or set(shards) != set(range(len(SHARDS)))):
        raise ValueError("Expected four stage shards")
    layouts = []
    for rank in range(len(SHARDS)):
        master, optimizer = shards[rank]
        state = learner_state._optimizer_state(master, optimizer)
        if state != _sgd(master).state_dict():
            raise ValueError("Unexpected SGD configuration")
        layouts.append([(name, tuple(value.shape)) for name, value in master.items()])
    _validate_layout(layouts)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with writer(folder.parent):
        if folder.exists() or folder.is_symlink():
            raise FileExistsError(folder)
        if shutil.disk_usage(folder.parent).free < 4 * context["parameters"] + 64 * 2**20:
            raise OSError("Insufficient space for FP32 stage checkpoint")
        with tempfile.TemporaryDirectory(dir=folder.parent, prefix=f".{folder.name}.") as temp:
            pending = Path(temp)
            publish(pending / "binding.json", context["binding"])
            files = []
            for rank in range(len(SHARDS)):
                count = learner_state.save_rank(pending, "A", rank, *shards[rank],
                                                rng_state=context["rng_streams"])
                row = _record(pending, rank)
                if count != row["numel"]:
                    raise ValueError("Incorrect stage size")
                files.append(row)
            receipt = dict(context, files=files)
            publish(pending / "checkpoint.json", receipt)
            publish(pending / "seal.json", digest(receipt))
            pending.rename(folder)
            sync_dir(folder.parent)
    return receipt


def load_checkpoint(folder: Path, identity: str, step: int, history: list[str],
                    traces: list[dict]) -> dict:
    """Validate all hashes and names, then restore independent FP32 parameters."""
    folder = _directory(folder)
    expected = _binding(identity, step, history, traces)
    if not folder.is_dir() or {p.name for p in folder.iterdir()} != FILES:
        raise ValueError("Incomplete or unexpected checkpoint members")
    for name in FILES:
        regular(folder / name)
    receipt = read(folder / "checkpoint.json")
    seal = read(folder / "seal.json")
    if (not isinstance(receipt, dict) or seal != digest(receipt)
            or file_hash(folder / "checkpoint.json") != seal
            or read(folder / "binding.json") != expected["binding"]
            or encoded({k: v for k, v in receipt.items() if k != "files"}) != encoded(expected)):
        raise ValueError("Checkpoint receipt does not match the requested update")
    records = [_record(folder, rank) for rank in range(len(SHARDS))]
    if encoded(receipt.get("files")) != encoded(records):
        raise ValueError("Corrupt stage checkpoint")
    layouts = [list(learner_state.layout_rank(folder / name, "A", rank).items())
               for rank, name in enumerate(SHARDS)]
    _validate_layout(layouts)
    result = {}
    for rank, layout in enumerate(layouts):
        # load_rank checks the binding, layout, stateless SGD configuration and
        # finiteness via mmap. Only one writable copy of the masters is needed.
        master = {name: torch.nn.Parameter(torch.empty(shape, dtype=torch.float32, device="cpu"))
                  for name, shape in layout}
        optimizer = _sgd(master)
        rng = learner_state.load_rank(folder, "A", rank, master, optimizer)
        if rng != expected["rng_streams"]:
            raise ValueError("Restored NPU generator states differ from the journal")
        result[rank] = master, optimizer
    return result
