"""Stream real multinomial inputs and replay on the second card, retaining only metrics and hashes."""
import argparse
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
from pathlib import Path
import platform
import sys
import time

import numpy as np

from build_data import record, rows, sha
from verify_inputs import BATCHES, LENGTHS, MODELS, verify_inputs

CHUNK = 16


def check_worker(prompt, learner_index, legacy_root=None):
    import torch
    legacy = Path(legacy_root or '../exp003-replay-20261212-01').resolve()
    expected = {'worker_ops.py': '6a7e18fef024941ae156c045743b8bd1583805739e593e65651b58a61768059d',
                'dense_worker.py': '48cd663de0d656a6cb9df7765026c63052a5a9028bb08cca72fcde32f69b98c8'}
    if legacy_root is None and not legacy.exists():
        return dict(hashes={}, position_hook='not_available', selected='HF eager cached on both devices',
                    reason='RUN-002 replay worker was not present on this host')
    if any(sha(legacy / k) != v for k, v in expected.items()):
        raise ValueError('Unexpected RUN-002 code')
    sys.path.insert(0, str(legacy))
    from worker_ops import track_inputs
    results = {}
    for batch in BATCHES:
        positions = torch.arange(len(prompt), device=f'npu:{learner_index}').repeat(batch)
        try:
            track_inputs(dict(mode='NRMA', kv={}), None, (), {'positions': positions})
            results[batch] = 'accepted'
        except RuntimeError as error:
            if str(error) != 'Single unpadded contiguous request required':
                raise
            results[batch] = str(error)
    if results[1] != 'accepted' or results[2] == 'accepted':
        raise RuntimeError('Reassess vLLM batch eligibility')
    print('RUN-002 packed position hook', results, flush=True)
    return dict(hashes=expected, position_hook=results, selected='HF eager cached on both devices')


def produce(conn, models, batches, sampler_index):
    from policy import load, sample, seed_for, torch
    with conn, torch.no_grad():
        for name in models:
            model = load(name, sampler_index, learner=False)
            prompt = rows(Path('data') / f'{name}_smoke.jsonl')[0]
            for batch in batches:
                torch.npu.reset_peak_memory_stats(sampler_index)
                inputs = torch.tensor([prompt] * batch, device=f'npu:{sampler_index}')
                seed = seed_for(2026121102, 'parity', name, batch)
                rng = torch.Generator(device=f'npu:{sampler_index}').manual_seed(seed)
                past = None
                for start in range(0, max(LENGTHS), CHUNK):
                    ids, weights = [], []
                    for _ in range(CHUNK):
                        inputs, q, past = sample(model, inputs, past, rng)
                        ids.append(inputs)
                        weights.append(q)
                    conn.send((name, batch, start, seed, torch.cat(ids, 1).cpu().numpy(),
                               torch.stack(weights).cpu().numpy(), torch.npu.max_memory_allocated(sampler_index)))
                del past
            del model
            torch.npu.empty_cache()


def compare(q, p, ids):
    from policy import ATOL, VOCAB
    if q.shape != p.shape or q.shape != (CHUNK, ids.shape[0], VOCAB) or q.dtype != np.float32:
        raise ValueError('Probability shape or dtype')
    if not np.all(np.take_along_axis(q, ids.T[..., None], axis=-1) > 0):
        raise ValueError('Selected token outside sampler support')
    diff = np.abs(q-p).max(axis=-1)
    a = q.astype(np.float64)
    b = p.astype(np.float64)
    if min(a.min(), b.min()) < 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite or negative probability')
    sa, sb = a.sum(-1), b.sum(-1)
    err = np.maximum(abs(sa-1), abs(sb-1))
    a /= sa[..., None]
    b /= sb[..., None]
    tv = np.abs(a-b).sum(-1) / 2
    kl = np.zeros_like(tv)
    for pos, lane in zip(*np.nonzero(tv), strict=True):
        mask = a[pos, lane] > 0
        qa, pb = a[pos, lane, mask], b[pos, lane, mask]
        kl[pos, lane] = np.dot(qa, np.log(qa/pb))
    metrics = np.stack([diff, tv, kl, abs(sa-1), abs(sb-1)], axis=-1)
    if not np.isfinite(metrics).all() or max(diff.max(), err.max()) > ATOL:
        raise ValueError(f'Probability gate failed {metrics.max(axis=(0,1))}')
    return metrics


def consume(conn, out, models, batches, learner_index, legacy_root):
    from policy import incremental, load, probabilities, torch
    summary = []
    for name in models:
        model = load(name, learner_index, learner=True)
        prompt = rows(Path('data') / f'{name}_smoke.jsonl')[0]
        if not summary:
            record(out / 'worker.json', check_worker(prompt, learner_index, legacy_root))
        for batch in batches:
            torch.npu.reset_peak_memory_stats(learner_index)
            started = time.monotonic()
            inputs = torch.tensor([prompt] * batch, device=f'npu:{learner_index}')
            past = None
            qhash = hashlib.sha256()
            short_q = {}
            totals, tokens = [], []
            for start in range(0, max(LENGTHS), CHUNK):
                model_id, size, offset, seed, ids, q, peak = conn.recv()
                if (model_id, size, offset) != (name, batch, start):
                    raise ValueError('Sampler and learner offsets differ')
                if start == 0:
                    short_q = {str(t): hashlib.sha256(memoryview(q[:t]).cast('B')).hexdigest()
                               for t in (3, 8)}
                qhash.update(memoryview(q).cast('B'))
                draws = torch.from_numpy(ids.T.copy()).to(f'npu:{learner_index}')
                tokens.extend(ids.T.tolist())
                preds = []
                with torch.no_grad():
                    for pos in range(CHUNK):
                        logits, past = incremental(model, inputs, past)
                        preds.append(probabilities(logits))
                        inputs = draws[pos, :, None]
                    p = torch.stack(preds).cpu().numpy()
                try:
                    totals.append(compare(q, p, ids))
                except ValueError as error:
                    record(out / 'failure.json', dict(model=name, batch=batch, start=start, seed=seed,
                           prompt=prompt, tokens=tokens, q_sha256=qhash.hexdigest(), error=str(error),
                           row_max_abs=np.abs(q-p).max(-1).astype(str).tolist(),
                           q_sums=q.sum(-1, dtype=np.float64).astype(str).tolist(),
                           p_sums=p.sum(-1, dtype=np.float64).astype(str).tolist()))
                    raise
                length = start + CHUNK
                if length in LENGTHS:
                    metrics = np.concatenate(totals)
                    row = dict(model=name, batch=batch, length=length, seed=seed, q_sha256=qhash.hexdigest(),
                               max_abs=float(metrics[..., 0].max()), max_tv=float(metrics[..., 1].max()),
                               max_kl=float(metrics[..., 2].max()), max_row_error=float(metrics[..., 3:].max()),
                               sampler_peak_bytes=peak, learner_peak_bytes=torch.npu.max_memory_allocated(learner_index),
                               elapsed_s=time.monotonic()-started)
                    summary.append(row)
                    print('PASS', json.dumps(row), flush=True)
            record(out / f'{name}_{batch}.json', dict(prompt=prompt, ids=tokens, short_q=short_q, metrics=metrics.tolist(),
                   columns=['max_abs', 'tv', 'kl', 'q_row_error', 'p_row_error']))
            del past
        del model
        torch.npu.empty_cache()
    return summary


def check_coverage(result, models, batches):
    expected = {(model, batch, length) for model in models for batch in batches for length in LENGTHS}
    actual = {(row['model'], row['batch'], row['length']) for row in result}
    if actual != expected or len(result) != len(expected):
        raise ValueError(f'Incomplete or duplicate probability results: {len(result)}/{len(expected)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', action='append', choices=MODELS)
    parser.add_argument('--batch', type=int, action='append', choices=BATCHES)
    parser.add_argument('--sampler-index', type=int, default=0)
    parser.add_argument('--learner-index', type=int, default=1)
    parser.add_argument('--legacy-root', type=Path)
    args = parser.parse_args()
    models = tuple(args.model or MODELS)
    batches = tuple(args.batch or BATCHES)
    if len(set(models)) != len(models) or len(set(batches)) != len(batches):
        parser.error('Duplicate model or batch')
    if args.sampler_index == args.learner_index or min(args.sampler_index, args.learner_index) < 0:
        raise SystemExit('sampler and learner must use different local NPU indices')
    verify_inputs(Path('data'))
    out = args.output
    out.mkdir()
    packages = ('torch', 'torch-npu', 'transformers', 'vllm', 'vllm-ascend', 'numpy')
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    record(out / 'environment.json', dict(python=sys.version, os=platform.platform(), versions=versions,
                                        sampler=args.sampler_index, learner=args.learner_index))
    ctx = mp.get_context('spawn')
    receiver, sender = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=produce, args=(sender, models, batches, args.sampler_index))
    worker.start()
    sender.close()
    try:
        result = consume(receiver, out, models, batches, args.learner_index, args.legacy_root)
    except BaseException:
        worker.terminate()
        raise
    finally:
        receiver.close()
        worker.join()
    if worker.exitcode:
        raise RuntimeError(f'Sampler exited {worker.exitcode}')
    check_coverage(result, models, batches)
    record(out / 'summary.json', result)
