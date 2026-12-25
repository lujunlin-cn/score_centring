"""Diagnostic only. Replay S1 step 4 from sealed S1 step 3 on the original NPU pair.

The production optimizer runs unmodified. Phase markers observe its Python lines.
Default mode requires bitwise reproduction of the sealed update. --timing-only
records differences to the original FP32 state and requires identical MC6
masters across repeats with the same gradient. THP changes are process-local.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import ctypes
import faulthandler
import hashlib
import inspect
import json
import math
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import time


BUNDLE = Path("/root/work/hajimi2026/r1r4_test/gsc-d22-466c30b.pyz")
RUN = Path("/root/work/filestorage/ckpt/exp002-v17-d22/run-001")
SEED = 2026121401
PREVIOUS = RUN / str(SEED) / "step-03"
CURRENT = RUN / str(SEED) / "step-04"
PINS = {
    BUNDLE: "e3555af87cd766410a5f6f4bdcb8558c0ac4be2ad2277c5ca5247ca47f632dc7",
    RUN / "identity.json": "412a6eb1814f41857ca2c35132883a1ac9823d6fa0b5972b675d32be9b0f258a",
    PREVIOUS / "seal.json": "f909cc94daebdf2a825ece9490b5a4250a04c8bcf173d1925f349796ed0f5de9",
    CURRENT / "seal.json": "47c798c6d014e37a0f54631bfc045eeefe191d460c8db3782f716c79797713e1",
}
OPTIMIZER_SHA = "5ba6e188fb9d00ef9bddfb34d3fda76ed8f642d1c1d255cf91b332ebc3a9cda1"
# Keep a native (unprofiled) repetition in addition to the ABBA comparison.
TRIALS = (("A1", False), ("B1", True), ("B2", True), ("A2", False), ("native", False))


def emit(kind, **values):
    print(json.dumps(dict(kind=kind, utc_ns=time.time_ns(), **values), allow_nan=False), flush=True)


def sha(path):
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Unexpected input {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def snapshot():
    import resource
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return dict(perf_s=time.perf_counter(), raw_s=time.clock_gettime(time.CLOCK_MONOTONIC_RAW),
                utc_s=time.time_ns() / 1e9, user_s=usage.ru_utime, kernel_s=usage.ru_stime,
                minor=usage.ru_minflt, major=usage.ru_majflt,
                voluntary=usage.ru_nvcsw, involuntary=usage.ru_nivcsw)


def vmstat():
    keys = ("compact_stall", "compact_fail", "compact_success", "compact_free_scanned",
            "compact_migrate_scanned", "thp_fault_alloc", "thp_fault_fallback",
            "allocstall_movable", "pgscan_direct")
    return {name: int(value) for name, value in
            (line.split() for line in Path("/proc/vmstat").read_text().splitlines()) if name in keys}


def difference(end, start):
    return {k: end[k] - v for k, v in start.items()}


def thp(disabled=None):
    # PR_GET_THP_DISABLE = 42. PR_SET_THP_DISABLE = 41. No host settings are changed.
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    if disabled is not None and prctl(41, int(disabled), 0, 0, 0) < 0:
        raise OSError(ctypes.get_errno(), "PR_SET_THP_DISABLE")
    result = prctl(42, 0, 0, 0, 0)
    if result not in (0, 1) or (disabled is not None and result != int(disabled)):
        raise RuntimeError("Unexpected process THP setting")
    return result


@contextmanager
def phases(step, events, enabled):
    """Read only line transitions in the pinned step implementation, not torch internals."""
    if not enabled:
        yield
        return
    function = inspect.unwrap(step)
    lines, start = inspect.getsourcelines(function)
    labels = {
        "total = sum(token_counts)": "copy_normalize",
        "norm = torch.nn.utils.clip_grad_norm_": "clip",
        "before = {": "clone",
        "self.optimizer.step()": "sgd",
        "self.optimizer.zero_grad(": "zero_grad",
        "squared_delta = 0.": "measure_displacement_and_bf16_changes",
        "self.project()": "project",
        "return dict(valid_tokens=": "return",
    }
    marks = {i: label for i, line in enumerate(lines, start)
             for text, label in labels.items() if line.strip().startswith(text)}
    if list(marks.values()) != list(labels.values()):
        raise ValueError("Optimizer lines do not match the reviewed implementation")

    def note(code, line):
        if line in marks and (not events or events[-1][0] != marks[line]):
            events.append((marks[line], snapshot()))

    monitor = sys.monitoring
    tool = monitor.PROFILER_ID
    monitor.use_tool_id(tool, "D22 step timing")
    try:
        monitor.register_callback(tool, monitor.events.LINE, note)
        monitor.set_local_events(tool, function.__code__, monitor.events.LINE)
        yield
    finally:
        monitor.set_local_events(tool, function.__code__, 0)
        monitor.register_callback(tool, monitor.events.LINE, None)
        monitor.free_tool_id(tool)
    if [name for name, _ in events if name in labels.values()] != list(labels.values()):
        raise ValueError("Invalid phase order")


def timed_step(trial, gradients, counts, label, disable):
    import torch
    previous = thp()
    if previous:
        raise RuntimeError("Baseline THP state changed")
    events = []
    emit("begin", label=label, thp_disabled=disable)
    try:
        thp(disable)
        faulthandler.dump_traceback_later(75, repeat=True)
        with phases(type(trial).step, events, label != "native"):
            host = vmstat()
            events.append(("call", snapshot()))
            start = time.perf_counter()
            info = trial.step(gradients, counts, require_signal=True)
            events.append(("synchronize", snapshot()))
            torch.npu.synchronize()
            elapsed = time.perf_counter() - start
            events.append(("end", snapshot()))
            host_delta = difference(vmstat(), host)
    finally:
        faulthandler.cancel_dump_traceback_later()
        thp(previous)
    times = {name: difference(end, begin) for (name, begin), (_, end) in zip(events, events[1:])}
    totals = difference(events[-1][1], events[0][1])
    emit("timing", label=label, optimizer_s=elapsed, clocks=totals,
         phases=times, host_vmstat=host_delta, sgd=info, thp_restored=thp() == previous)
    return info


def master_error(trial, arm):
    import torch
    state = torch.load(CURRENT / (arm + ".pt"), map_location="cpu", mmap=True, weights_only=True)
    maximum = squared = 0.0
    changed = 0
    for name, value in trial.master.items():
        saved = state["master"][name]
        if value.shape != saved.shape or value.dtype != saved.dtype:
            raise ValueError("Different master layout")
        for x, y in zip(value.detach().flatten().split(2**22), saved.flatten().split(2**22), strict=True):
            delta = x.double() - y.double()
            changed += int(delta.count_nonzero())
            maximum = max(maximum, float(delta.abs().max()))
            squared += float(delta.dot(delta))
    return dict(changed=changed, max_abs=maximum, l2=math.sqrt(squared))


def close_stats(actual, expected):
    return actual.keys() == expected.keys() and all(
        actual[key] == value or (
            isinstance(value, float) and math.isclose(actual[key], value, rel_tol=2e-6, abs_tol=2e-9)
        ) for key, value in expected.items()
    )


def check_weights(trial, expected, arm, label, info, master_sha, timing_only):
    from recovery_gate import tensor_digest
    actual = tensor_digest(trial.master)
    projection = tensor_digest(dict(trial.model.named_parameters()))
    same = info == expected["sgd"] and actual == master_sha and projection == expected["bf16"]
    error = master_error(trial, arm) if actual != master_sha else dict(changed=0, max_abs=0., l2=0.)
    timing_match = projection == expected["bf16"] and close_stats(info, expected["sgd"])
    emit("check", label=label, arm=arm, fp32=actual, expected_fp32=master_sha,
         bf16=projection, expected_bf16=expected["bf16"], sgd_equal=info == expected["sgd"],
         checkpoint=expected["checkpoint"], passed=same, fp32_error=error, timing_match=timing_match)
    if not (same or (timing_only and timing_match)):
        raise ValueError("Replay changed the sealed update")
    return actual


def inputs(code, identity, sampler):
    from runtime11 import digest
    tokenizer, valid, schedule, _ = code["inputs"](SEED)
    groups = []
    with TemporaryDirectory(prefix="d22-timing-") as scratch:
        for position in range(24, 32):
            path = CURRENT / f"group-{position:03}"
            temp = Path(scratch) / path.name
            temp.mkdir()
            trace, parts, _ = code["sample"](sampler, tokenizer, valid, schedule[position], SEED, "train")
            wires, receipt = code["encode_group"](parts, trace, SEED, position, temp, defaultdict(float))
            if trace != read(path / "trace.json") or receipt != read(path / "receipt.json"):
                raise ValueError("S1 sample changed")
            for pair, packet in enumerate(wires):
                for arm, data in packet.items():
                    if data != (path / f"{arm}_{pair}.bin").read_bytes():
                        raise ValueError("S1 packet changed")
            groups.append((parts, trace, wires, receipt))
            emit("group", position=position, tokens=trace["valid_tokens"], q=trace["q_sha256"])
    record = read(CURRENT / "step.json")
    counts = [g[1]["valid_tokens"] for g in groups]
    if (identity != read(RUN / "identity.json") or digest([g[3] for g in groups]) != record["batch"]
            or sum(counts) != record["tokens"] or record["mixed"] != 4):
        raise ValueError("Unmatched batch")
    return groups, counts


def replay(code, torch, identity, timing_only):
    import fast_learner
    import recovery_gate
    from policy import load
    from recovery_gate import TrialLearner, tensor_digest
    from runtime11 import release_sampler
    if sha(Path(recovery_gate.__file__)) != OPTIMIZER_SHA:
        raise ValueError("Optimizer code changed")
    record = read(CURRENT / "step.json")
    expected_hashes = {}
    for arm in ("L0", "MC6"):
        weights = torch.load(CURRENT / (arm + ".pt"), map_location="cpu", mmap=True, weights_only=True)
        expected_hashes[arm] = tensor_digest(weights["master"])
        del weights
    sampler = load(identity["model"], 0, learner=False)
    model = load(identity["model"], 1, learner=True)
    if tensor_digest(dict(model.named_parameters())) != record["initial_bf16"]:
        raise ValueError("Changed initial weights")
    states = {arm: TrialLearner(model) for arm in code["ARMS"]}
    fast_learner.prepare_buckets(model)
    try:
        groups, counts = inputs(code, identity, sampler)
        torch.npu.set_device(1)
        for arm in ("L0", "MC6"):
            trial = states[arm]
            expected = record["arms"][arm]
            code["restore"](trial, PREVIOUS, identity, SEED, 3, arm)
            costs = defaultdict(float)
            grads = code["gradient"](model, groups, arm, costs)
            emit("gradient", arm=arm, costs=costs, batch=record["batch"])
            # Preserve the production order and both L0 comparison tensors in RAM.
            before = {k: p.detach().clone() for k, p in trial.master.items()}
            if arm == "L0":
                info = timed_step(trial, grads, counts, "L0", False)
                for key, master in trial.master.items():
                    before[key].neg_().add_(master.detach())
                reference_gradient, reference_update = grads, before
                check_weights(trial, expected, arm, "L0", info, expected_hashes[arm], timing_only)
                continue
            for index, (label, disable) in enumerate(TRIALS):
                if index:
                    code["restore"](trial, PREVIOUS, identity, SEED, 3, arm)
                info = timed_step(trial, grads, counts, label, disable)
                actual = check_weights(trial, expected, arm, label, info, expected_hashes[arm], timing_only)
                if index and actual != first_mc6:
                    raise ValueError("Same MC6 gradients produced different FP32 weights")
                if index == 0:
                    first_mc6 = actual
                    for key, master in trial.master.items():
                        before[key].neg_().add_(master.detach())
                    gradient = code["geometry"](reference_gradient, grads, 1 / sum(counts))
                    update = code["geometry"](reference_update, before)
                    exact = gradient == expected["gradient"] and update == expected["update"]
                    emit("geometry", gradient=gradient, update=update, exact=exact)
                    if not exact and not (timing_only and close_stats(gradient, expected["gradient"])
                                          and close_stats(update, expected["update"])):
                        raise ValueError("Sealed gradient or update geometry differs")
    finally:
        release_sampler(sampler)
        fast_learner.release_buckets(model)


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    with (RUN.parent / "test.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if read(RUN / "complete.json")["status"] != "COMPLETE":
            raise ValueError("Training must have finished")
        if any(sha(path) != pin for path, pin in PINS.items()):
            raise ValueError("Unexpected S1 source")
        emit("source", script=sha(Path(__file__).resolve()), bundle=PINS[BUNDLE], seed=SEED, step=4,
             timing_only=args.timing_only,
             sealed_optimizer_s=read(CURRENT / "step.json")["arms"]["MC6"]["costs"]["optimizer_s"],
             timer=str(time.get_clock_info("perf_counter")), thp=thp(),
             host_thp=Path("/sys/kernel/mm/transparent_hugepage/enabled").read_text().strip(),
             host_defrag=Path("/sys/kernel/mm/transparent_hugepage/defrag").read_text().strip())
        code = runpy.run_path(str(BUNDLE), run_name="timing_replay")
        sys.path.insert(0, str(BUNDLE))
        torch = code["start_worker"]()
        identity = code["identity"]()
        if identity != read(RUN / "identity.json") or code["BUNDLE"] != BUNDLE:
            raise ValueError("Changed model or environment")
        parent = read(PREVIOUS.parent / "reload-02.json")["seal"]
        for step, folder in ((3, PREVIOUS), (4, CURRENT)):
            parent = code["check_seal"](folder, identity, SEED, step, parent)
            if parent != read(folder.parent / f"reload-{step:02}.json")["seal"]:
                raise ValueError("Unverified checkpoint")
        replay(code, torch, identity, args.timing_only)
        emit("complete", seed=SEED, step=4, repeats=len(TRIALS), production_writes=0,
             timing_only=args.timing_only)


if __name__ == "__main__":
    main()
