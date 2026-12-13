"""Validate the exact production sampler interface on one spare author_smoke device.

Run on either g02 host with a fresh tag, e.g.
python3 -Bu probe_graph_sampling.py trial01 --pair 2,3
Only the first logical device in the specified pair is visible to this probe.
Use --group for an additional full group comparison against reward_gate.generate.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import socket
import sys
import threading
import time

from parallel_sampling import CODE, GATE, NODE, STORE, WIDTH, allowed, check_reference, hashes, smoke_inputs


def watch():
    while True:
        try:
            if not allowed():
                print('RELEASE_SPARE', flush=True)
                os._exit(3)
        except Exception as error:
            print('GUARD_ERROR', repr(error), flush=True)
            os._exit(4)
        time.sleep(0.5)


def first_lengths(ids, eos):
    return [next((i for i, token in enumerate(lane, 1) if token == eos), 1024)
            for lane in zip(*ids, strict=True)]


def checked_draw(sampler, prompt, seed, eos, output, label):
    from build_data import record
    from graph_sampling import sample_microbatch
    from policy import VOCAB, torch
    torch.npu.set_device(0)
    stream = torch.npu.current_stream()
    torch.npu.reset_peak_memory_stats(0)
    started = time.monotonic()
    ids, q = sample_microbatch(sampler, prompt, WIDTH, seed, eos)
    elapsed = time.monotonic() - started
    if torch.npu.current_device() != 0 or torch.npu.current_stream() != stream:
        raise RuntimeError('Sampler left a different stream or device active')
    if (ids.shape != (len(ids), WIDTH, 1) or q.shape != (len(ids), WIDTH, VOCAB)
            or ids.device.type != 'cpu' or q.device.type != 'cpu' or q.requires_grad):
        raise ValueError('Unexpected sampler output shape or device')
    tokens = ids.squeeze(-1)
    checksums = hashes(tokens, q)
    evidence = dict(thread=threading.current_thread().name, eos=eos, seed=seed,
                    elapsed_s=elapsed, tokens_per_second=len(tokens)*WIDTH/elapsed,
                    peak_bytes=torch.npu.max_memory_allocated(0), tokens=tokens.tolist(),
                    q_sha256=checksums, lengths=first_lengths(tokens.tolist(), eos))
    record(output / f'{label}.json', evidence)
    print('DRAW', label, elapsed, len(tokens), evidence['lengths'], flush=True)
    return tokens, q, checksums


def check_group(sampler, name, prompt, output):
    import reward_gate
    from build_data import record, rows, sha
    from graph_sampling import generate
    from policy import DATA, seed_for, torch
    from transformers import AutoTokenizer
    from verify_inputs import MANIFESTS
    manifest = DATA / 'data_manifest.json'
    file = DATA / 'smoke.jsonl'
    if (sha(manifest) != MANIFESTS[manifest.name]
            or sha(file) != json.loads(manifest.read_text())['splits']['smoke']['sha256']):
        raise ValueError('Changed pressure question')
    row, = rows(file)
    path = json.loads((DATA / 'weights.json').read_text())[name]['path']
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    seeds = [seed_for(2026121102, 'graph_smoke', row['semantic_id'], i) for i in range(0, 8, WIDTH)]
    results = []
    for mode, function in [('graph', generate), ('hf', reward_gate.generate)]:
        begin = time.monotonic()
        outcomes, parts, draws, error = function(sampler, tokenizer, valid, prompt, row, WIDTH, purpose='graph_smoke')
        elapsed = time.monotonic() - begin
        evidence = dict(seeds=draws, row_error=error, outcomes=outcomes, lengths=[p[2] for p in parts])
        record(output / f'group_{mode}.json', dict(elapsed_s=elapsed, **evidence))
        if seeds != draws or len(parts) != 4 or len(outcomes) != 8 or not 0 <= error <= 2e-6:
            raise ValueError('Group assembly failed')
        results.append((evidence, parts))
        print('GROUP', mode, elapsed, evidence['lengths'], flush=True)
    if results[0][0] != results[1][0]:
        raise ValueError('Group evidence changed')
    for a, b in zip(results[0][1], results[1][1], strict=True):
        if not torch.equal(a[0], b[0]) or not torch.equal(a[1].view(torch.int32), b[1].view(torch.int32)):
            raise ValueError('Group token or probability mismatch')


def run(output, pair, group):
    from build_data import record, sha
    from graph_sampling import _bind
    from policy import MODELS, load, seed_for, torch
    name = MODELS[NODE]
    prompt, expected_ids, expected_hashes = smoke_inputs(name)
    if sha(CODE / 'reward_gate.py') != '8e44ca6d3a621b7dccfee377340b85c5639161a0ceb80b19a4516a1fe7708360':
        raise ValueError('Frozen reward gate changed')
    seed = seed_for(2026121102, 'parity', name, WIDTH)
    sources = [Path(__file__), Path(__file__).with_name('parallel_sampling.py'),
               Path(__file__).with_name('graph_sampling.py'), CODE / 'policy.py', CODE / 'reward_gate.py']
    record(output / 'input.json', dict(host=socket.gethostname(), pair=pair, device=pair[0], model=name,
           width=WIDTH, prompt=prompt, seed=seed, sources={f.name: sha(f) for f in sources}))
    sampler = load(name, 0, learner=False)
    if torch.npu.device_count() != 1:
        raise RuntimeError('Probe requires only the selected sampler card')
    pressure = checked_draw(sampler, prompt, seed, -1, output, 'pressure')
    ids, q, digests = pressure
    if len(ids) != 1024:
        raise ValueError('Incomplete pressure trajectory')
    check_reference(ids, digests, expected_ids, expected_hashes)
    decoder = _bind(sampler, WIDTH).decoder
    eos = sampler.config.eos_token_id
    if eos != 151645:
        raise ValueError('EOS token changed')
    lengths = first_lengths(expected_ids, eos)
    extent = ((max(lengths)+15)//16)*16
    # Change calling threads with the same sampler and then return to the original thread.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='sampler') as pool:
        replay = pool.submit(checked_draw, sampler, prompt, seed, eos, output, 'eos').result()
    actual, probabilities, _ = replay
    if (len(actual) != extent or not torch.equal(ids[:extent], actual)
            or not torch.equal(q[:extent].view(torch.int32), probabilities.view(torch.int32))):
        raise ValueError('EOS timing, tokens or FP32 probabilities changed')
    del pressure, ids, q, replay, actual, probabilities
    ids, q, repeated = checked_draw(sampler, prompt, seed, -1, output, 'pressure_repeat')
    if len(ids) != 1024:
        raise ValueError('Incomplete pressure replay')
    check_reference(ids, repeated, expected_ids, expected_hashes)
    del ids, q
    if group:
        check_group(sampler, name, prompt, output)
    if _bind(sampler, WIDTH).decoder is not decoder or not decoder.ready:
        raise ValueError('Decoder was replaced during replay')
    evidence = dict(model=name, pair=pair, lengths=lengths, eos_extent=extent, full_q_sha256=digests[1024],
                    full_repeats=2, threaded_eos=True, group_checked=group)
    record(output / 'summary.json', evidence)
    print('MATCH', json.dumps(evidence), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--pair', choices=('0,1', '2,3'), required=True)
    parser.add_argument('--group', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,48}', args.tag):
        parser.error('Expected a fresh simple label')
    if not allowed():
        raise RuntimeError('Spare window closed')
    threading.Thread(target=watch, daemon=True).start()
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=args.pair[0], OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    os.environ.pop('EXP002_PAIR', None)
    sys.path.insert(0, str(CODE))
    os.chdir(GATE / f'node_{NODE}')
    output = STORE / f'engineering-graph-{args.tag}' / f'node_{NODE}' / f'card_{args.pair[0]}'
    output.mkdir(parents=True)
    run(output, args.pair, args.group)


if __name__ == '__main__':
    main()
