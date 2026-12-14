"""Compare eager and fused width-two evaluation before and after in-place A.pt recovery.

    python3 -Bu probe_checkpoint_sampling.py NEW_OUTPUT --device 2

Only the pinned author_smoke prompt and the node-specific one-step engineering
checkpoint are eligible. Every sampled token and every FP32 q row is compared.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

from probe_adapted_diagnostics import EOS, SEEDS, checkpoint_path, read, restore_engineering
from probe_block_reference import CANDIDATE, G03, WIDTH, bind, checksum, q_hash


@contextmanager
def count_draws():
    """Observe existing RNG objects without generating any extra samples."""
    import torch
    draw = torch.multinomial
    generators, counts = {}, {}

    def observed(q, num_samples, *args, generator=None, **kwargs):
        if generator is None or tuple(q.shape[:1]) != (WIDTH,) or q.ndim != 2 or num_samples != 1:
            raise ValueError('Expected a single width-two draw on an explicit generator')
        # Retain the four objects to prevent identity reuse after an eager pair ends.
        key = id(generator)
        if key not in generators:
            seed = generator.initial_seed()
            if seed in counts:
                raise RuntimeError('Multiple generators share a sampling seed')
            generators[key] = generator, seed
            counts[seed] = 0
        counts[generators[key][1]] += 1
        return draw(q, num_samples, *args, generator=generator, **kwargs)

    with patch.object(torch, 'multinomial', observed):
        yield counts


def inspect_group(trace, parts, counts, seeds, eos, vocab):
    import torch
    from policy import ATOL
    if (trace['seeds'] != seeds or list(counts) != seeds or len(set(seeds)) != 4
            or len(parts) != 4 or len(trace['outcomes']) != 8):
        raise RuntimeError('Unexpected generator identity, order or group size')
    pairs = []
    for pair, (tokens, q, lengths) in enumerate(parts):
        limit = max(lengths)
        draws = counts[seeds[pair]]
        if (len(lengths) != WIDTH or min(lengths) < 1 or limit > 1024 or draws != ((limit+15)//16)*16
                or tokens.shape != (limit, WIDTH, 1) or tokens.dtype != torch.long
                or q.shape != (limit, WIDTH, vocab) or q.dtype != torch.float32 or q.requires_grad
                or tokens.device.type != 'cpu' or q.device.type != 'cpu'):
            raise ValueError('Changed EOS block, token shape or FP32 probability layout')
        error = 0.
        for start in range(0, limit, 32):
            rows = q[start:start+32]
            delta = (rows.sum(-1, dtype=torch.float64)-1.).abs().max().item()
            if not 0 <= delta <= ATOL or rows.min().item() < 0 or (rows.gather(-1, tokens[start:start+32]) <= 0).any():
                raise ValueError('Invalid sampled probability row')
            error = max(error, delta)
        for lane, length in enumerate(lengths):
            outcome = trace['outcomes'][WIDTH*pair+lane]
            ids = tokens[:, lane, 0].tolist()
            actual = ids.index(eos)+1 if eos in ids else 1024
            if (length != actual or outcome['tokens'] != ids[:length] or outcome['truncated'] != (eos not in ids)
                    or outcome['q_sha256'] != q_hash(q[:length, lane])):
                raise ValueError('Changed first EOS, reward input or active FP32 q hash')
        pairs.append(dict(seed=seeds[pair], lengths=lengths, draws=draws, max_row_error=error,
                          token_sha256=q_hash(tokens), q_sha256=q_hash(q)))
    return pairs


def compare(expected, actual):
    import torch
    if len(expected) != 4 or len(actual) != 4:
        raise RuntimeError('Incomplete evaluation group')
    for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
        if left[2] != right[2] or not torch.equal(left[0], right[0]):
            raise RuntimeError(f'Changed lengths or token IDs in pair {index}')
        if not torch.equal(left[1].view(torch.int32), right[1].view(torch.int32)):
            raise RuntimeError(f'Changed FP32 q bytes in pair {index}')


def signature_change(before, after):
    if len(before) != len(after) or not before:
        raise RuntimeError('Learner parameter count changed')
    if any(x[:3] != y[:3] for x, y in zip(before, after, strict=True)):
        raise RuntimeError('Checkpoint recovery replaced parameter storage')
    changes = sum(x[3] != y[3] for x, y in zip(before, after, strict=True))
    if not changes:
        raise RuntimeError('No parameter version changed during in-place recovery')
    return dict(pointers_preserved=True, version_changes=changes, parameters=len(before))


def sample(output, key, engine, args, seeds, synchronize, reset_peak, get_peak):
    import torch
    from build_data import record
    from parallel_diagnostics import fused_group
    from reward_gate import generate as eager
    from training import rollout
    model, tokenizer, *_ = args
    synchronize()
    reset_peak()
    start = time.monotonic()
    with count_draws() as counts:
        if engine == 'eager':
            trace, parts = rollout(*args, sample_group=eager)
        else:
            trace, parts = fused_group(*args)
    synchronize()
    elapsed = time.monotonic()-start
    peak = get_peak()
    if any(p.grad is not None for p in model.parameters()) or torch.is_grad_enabled() is False:
        raise RuntimeError('Evaluation changed the learner gradient context')
    pairs = inspect_group(trace, parts, counts, seeds, tokenizer.eos_token_id, model.config.vocab_size)
    timing = dict(seconds=elapsed, valid_tokens=trace['valid_tokens'], tokens_per_s=trace['valid_tokens']/elapsed,
                  peak_bytes=peak, peak_gib=peak/(1 << 30))
    record(output/f'{key}_{engine}.json', dict(timing=timing, pairs=pairs, trace=trace))
    print('EVALUATION', key, engine, timing, [p['lengths'] for p in pairs], flush=True)
    return trace, parts, pairs, timing


def paired(output, key, args, *, previous, synchronize, reset_peak, get_peak):
    from build_data import record
    from fused_rollout import _bind, _Session
    from policy import seed_for
    model, _, _, row, _, width, seed, purpose = args
    signature = _Session.parameters(model)
    session = _bind(model, width)
    if session.decoder is not previous:
        raise RuntimeError('Unexpected decoder before sampling')
    seeds = [seed_for(seed, purpose, row['semantic_id'], offset) for offset in range(0, 8, WIDTH)]
    trace, reference, pairs, baseline = sample(output, key, 'eager', args, seeds, synchronize, reset_peak, get_peak)
    timing = {'eager': baseline}
    decoder = None
    for engine in ('capture', 'reuse'):
        actual, parts, report, timing[engine] = sample(output, key, engine, args, seeds, synchronize, reset_peak, get_peak)
        compare(reference, parts)
        if actual != trace or report != pairs:
            raise RuntimeError(f'Changed reward, EOS boundary, q or RNG stream on {key}/{engine}')
        if session.signature != signature or _Session.parameters(model) != signature:
            raise RuntimeError('Evaluation parameters changed')
        if engine == 'capture':
            decoder = session.decoder
            if decoder is None or decoder is previous or not decoder.ready:
                raise RuntimeError('Stale graph after checkpoint recovery')
        elif decoder is not session.decoder:
            raise RuntimeError('Graph was lost between fixed-policy evaluations')
        del parts
    result = dict(q_sha256=trace['q_sha256'], exact=True, timings=timing, seeds=seeds,
                  pairs=pairs, graph_captured=True, graph_reused=True,
                  speedup=baseline['seconds']/timing['reuse']['seconds'])
    record(output/f'{key}_comparison.json', result)
    return result, decoder


def run(output, node, args):
    from transformers import AutoTokenizer
    from build_data import record, rows
    from fused_rollout import _Session
    from policy import DATA, MODELS, load, torch
    from recovery_gate import tensor_digest
    from verify_inputs import MANIFESTS
    import training
    import parallel_diagnostics
    name = MODELS[node]
    for file in ('data_manifest.json', 'weights.json', f'{name}.json'):
        if checksum(DATA/file) != MANIFESTS[file]:
            raise ValueError(f'Changed frozen manifest {file}')
    smoke = read(DATA/'data_manifest.json')['splits']['smoke']
    rendered = read(DATA/f'{name}.json')['splits']['smoke']
    if (smoke['source'] != 'author_smoke' or checksum(DATA/'smoke.jsonl') != smoke['sha256']
            or checksum(DATA/f'{name}_smoke.jsonl') != rendered['sha256']):
        raise ValueError('Changed author_smoke prompt')
    row, = rows(DATA/'smoke.jsonl')
    prompt, = rows(DATA/f'{name}_smoke.jsonl')
    folder = checkpoint_path(node)
    seed = SEEDS[args.index]
    directory = Path(__file__).resolve().parent
    if Path(training.__file__).resolve().parent != directory:
        raise ValueError('Deploy current training.py next to this probe')
    record(output/'input.json', dict(engineering_only=True, training_updates=0, model=name, device=args.device,
           host=socket.gethostname(), command=sys.argv, g03=CANDIDATE, checkpoint=str(folder),
           seed=seed, semantic_id=row['semantic_id'], prompt=prompt, smoke_sha256=smoke['sha256'],
           diagnostics=parallel_diagnostics.parallel_plan(), started=datetime.now(timezone.utc).isoformat(),
           files={p.name: checksum(p) for p in sorted(directory.glob('*.py'))}))
    tokenizer = AutoTokenizer.from_pretrained(read(DATA/'weights.json')[name]['path'], local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    learner = load(name, 0, learner=True)
    if torch.npu.device_count() != 1 or tokenizer.eos_token_id != EOS or not all(p.requires_grad for p in learner.parameters()):
        raise RuntimeError('Expected trainable Qwen3 on one NPU')
    inputs = learner, tokenizer, valid, row, prompt, WIDTH, seed, 'evaluation'
    clocks = dict(synchronize=torch.npu.synchronize, reset_peak=lambda: torch.npu.reset_peak_memory_stats(0),
                  get_peak=lambda: torch.npu.max_memory_allocated(0))
    initial_hash = tensor_digest(dict(learner.named_parameters()))
    before = _Session.parameters(learner)
    initial, decoder = paired(output, 'initial', inputs, previous=None, **clocks)
    start = time.monotonic()
    checkpoint = restore_engineering(learner, folder, name, dict(prompt=prompt, semantic_id=row['semantic_id']))
    restore = signature_change(before, _Session.parameters(learner))
    restore.update(seconds=time.monotonic()-start, checkpoint=checkpoint, initial_bf16=initial_hash,
                   weights_changed=initial_hash != checkpoint['projected'])
    record(output/'restore.json', restore)
    print('IN_PLACE_RESTORE', restore, flush=True)
    updated, _ = paired(output, 'restored', inputs, previous=decoder, **clocks)
    if tensor_digest(dict(learner.named_parameters())) != checkpoint['projected']:
        raise RuntimeError('Evaluation changed restored parameters')
    summary = dict(engineering_only=True, training_updates=0, model=name, initial=initial, restored=updated,
                   restore=restore, q_changed=initial['q_sha256'] != updated['q_sha256'],
                   finished=datetime.now(timezone.utc).isoformat(),
                   files={p.name: checksum(p) for p in sorted(output.iterdir()) if p.is_file()})
    record(output/'summary.json', summary)
    print('CHECKPOINT_SAMPLING', name, initial['speedup'], updated['speedup'], summary['q_changed'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=range(4), required=True)
    parser.add_argument('--index', type=int, choices=range(3), default=0)
    args = parser.parse_args()
    output = args.output.resolve()
    node = bind(args.device, 'A')
    # Prefer this release's training.rollout(sample_group=...) over the older g03 caller.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    output.mkdir()
    try:
        run(output, node, args)
    except BaseException as exc:
        with (output/'failure.json').open('x', encoding='utf-8') as stream:
            json.dump(dict(error=repr(exc), time=datetime.now(timezone.utc).isoformat()), stream)
        raise


if __name__ == '__main__':
    main()
