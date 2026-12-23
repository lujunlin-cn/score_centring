"""Isolated JAX CPU evaluation of the authors' unmodified SC loss, in small batches."""
from pathlib import Path
import os
import sys

if __name__ == "__main__":
    sys.path.insert(0, os.environ["EXP002_JAX_ROOT"])
    sys.path.insert(1, str(Path(__file__).resolve().parent))
    from bindings import WIRE, checked, PINS
    checked(WIRE / "wires14.py", PINS["wires14.py"])
    sys.path.insert(2, str(WIRE))

import numpy as np
import wires14

HEADS = ("TOP32", "TOP128")
DIRECT = ("L0", *HEADS)


def worker(rows, vocab, lane):
    # _author_derivative pins losses.py by SHA and checks JAX 0.7.2 and CPU.
    derivative = wires14._author_derivative(lane)
    source = sys.stdin.buffer
    sink = sys.stdout.buffer
    size = wires14.BATCH
    for start in range(0, rows, size):
        n = min(rows - start, size)
        logits = np.empty((size, vocab), dtype="<f4")
        actions = np.empty(size, dtype="<i4")
        full = np.empty_like(logits)
        for array in (logits, actions, full):
            wires14._read_into(source, array[:n])
            array[n:] = array[n - 1]
        base = dict(tokens=np.stack((np.zeros_like(actions), actions), axis=1),
                    mask=np.broadcast_to(np.array([[False, True]]), (size, 2)),
                    advantages=np.ones(size, np.float32),
                    sampling_token_logprobs=np.repeat(full[np.arange(size), actions, None], 2, axis=1))
        evidence = [dict(base, sampling_vocab_logprobs=np.repeat(full[:, None], 2, axis=1))]
        for k in (32, 128):
            head = np.empty((size, k), dtype=wires14.TOP)
            wires14._read_into(source, head[:n])
            head[n:] = head[n - 1]
            ids, logs = head["id"], head["logprob"]
            if (np.any(ids < 0) or np.any(ids >= vocab) or not np.isfinite(logs).all()
                    or np.any(np.diff(logs, axis=1) > 0)
                    or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)):
                raise ValueError("Invalid Top-k message")
            evidence.append(dict(base, center_ids=np.repeat(ids[:, None], 2, axis=1),
                                 center_logprobs=np.repeat(logs[:, None], 2, axis=1)))
        for batch in evidence:
            values = np.asarray(derivative(logits, batch))
            if values.dtype != np.float32 or values.shape != logits.shape or not np.isfinite(values).all():
                raise ArithmeticError("Invalid SC derivative")
            sink.write(np.ascontiguousarray(values[:n]))
        sink.flush()


def score_block(logits, actions, raw, packets, lane):
    import subprocess
    rows, vocab = wires14._shape(raw)
    actions = wires14._actions(actions, vocab)
    if (len(actions) != rows or logits.shape != raw.shape or logits.dtype != np.float32
            or not np.isfinite(logits).all()):
        raise ValueError("Invalid score input")
    for k in (32, 128):
        wires14._check_payload(packets[f"TOP{k}"], rows * 8 * k)
    result = {name: np.empty_like(logits) for name in DIRECT}
    command = [sys.executable, "-IB", str(Path(__file__)), str(rows), str(vocab), str(lane)]
    env = dict(os.environ, JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as child:
        try:
            for start in range(0, rows, wires14.BATCH):
                stop = min(rows, start + wires14.BATCH)
                current = slice(start, stop)
                for data in (logits[current], actions[current], wires14._full_logs(raw[current], actions[current])):
                    wires14._write_all(child.stdin, np.ascontiguousarray(data))
                for k in (32, 128):
                    wires14._write_all(child.stdin, packets[f"TOP{k}"][start * k * 8:stop * k * 8])
                child.stdin.flush()
                for name in DIRECT:
                    wires14._read_into(child.stdout, result[name][current])
            child.stdin.close()
            if child.stdout.read(1) or child.wait():
                raise ValueError("SC worker failed")
        except BaseException:
            child.kill()
            raise
    return result


if __name__ == "__main__":
    worker(*map(int, sys.argv[1:]))
