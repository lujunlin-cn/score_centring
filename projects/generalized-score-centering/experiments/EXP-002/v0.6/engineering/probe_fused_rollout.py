"""Compare EOS-aware fused sampling against four independent g03 width-two calls.

Deploy alongside fused_behavior.py and fused_rollout.py. Example on either host:
    python3 -Bu probe_fused_rollout.py NEW_OUTPUT --device 2 --purpose training evaluation
Each purpose uses only the pinned author_smoke question. No optimizer or update.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import sys
import time

from fused_behavior import CANDIDATE, G03, GATE, WIDTH, checksum, compare, tensor_hash


def evidence(result):
    from interfaces import advantages
    outcomes, parts, seeds, error = result
    pairs = [dict(lengths=lengths, token_sha256=tensor_hash(ids), q_sha256=tensor_hash(q),
                  steps=16*((max(lengths)+15)//16)) for ids, q, lengths in parts]
    return dict(outcomes=outcomes, seeds=seeds, max_error=error, pairs=pairs,
                advantages=advantages([entry['reward'] for entry in outcomes]))


def bench(output, node, args):
    from transformers import AutoTokenizer
    from build_data import record, rows
    import fused_rollout
    import graph_sampling
    import reward_gate
    from policy import DATA, MODELS, load, torch
    from verify_inputs import MANIFESTS

    name = MODELS[node]
    for file in ('data_manifest.json', 'weights.json', f'{name}.json'):
        if checksum(DATA / file) != MANIFESTS[file]:
            raise ValueError(f'Changed input {file}')
    smoke = json.loads((DATA / 'data_manifest.json').read_bytes())['splits']['smoke']
    tokenized = json.loads((DATA / f'{name}.json').read_bytes())['splits']['smoke']
    source, prompts = DATA / 'smoke.jsonl', DATA / f'{name}_smoke.jsonl'
    if (smoke['source'] != 'author_smoke' or checksum(source) != smoke['sha256']
            or checksum(prompts) != tokenized['sha256']):
        raise ValueError('Smoke input mismatch')
    row, = rows(source)
    prompt, = rows(prompts)
    files = [Path(__file__), Path(fused_rollout.__file__), Path(sys.modules['fused_behavior'].__file__)]
    record(output / 'input.json', dict(host=socket.gethostname(), model=name, device=args.device,
           command=sys.argv, g03=CANDIDATE, code={p.name: checksum(p) for p in files},
           prompt=prompt, semantic_id=row['semantic_id'], seed=args.seed, purposes=args.purpose))
    info = json.loads((DATA / 'weights.json').read_bytes())[name]
    tokenizer = AutoTokenizer.from_pretrained(info['path'], local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    model = load(name, 0, learner=False)
    if torch.npu.device_count() != 1 or tokenizer.eos_token_id != 151645:
        raise ValueError('Unexpected host layout or EOS')

    def sample(tag, purpose, generate):
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats(0)
        start = time.monotonic()
        result = generate(model, tokenizer, valid, prompt, row, WIDTH, seed=args.seed, purpose=purpose)
        torch.npu.synchronize()
        elapsed = time.monotonic() - start
        peak = torch.npu.max_memory_allocated(0)
        data = evidence(result)
        steps = [item['steps'] for item in data['pairs']]
        print('SAMPLE', name, purpose, tag, elapsed, peak, steps, flush=True)
        record(output / f'{purpose}_{tag}.json', dict(seconds=elapsed, peak_bytes=peak, **data))
        return [(ids, q) for ids, q, _ in result[1]], data, elapsed

    for purpose in args.purpose:
        if purpose == 'evaluation':
            # Reproject the same sampler values to exercise in-place checkpoint refresh.
            with torch.no_grad():
                parameter = next(model.parameters())
                parameter.copy_(parameter.detach().clone())
        reference = reward_gate.generate if purpose == 'evaluation' else graph_sampling.generate
        baseline, expected, base_time = sample('reference', purpose, reference)
        for tag in ('fused', 'replay'):
            generated, measured, seconds = sample(tag, purpose, fused_rollout.generate)
            same_shapes = all(a[0].shape == b[0].shape and a[1].shape == b[1].shape
                              for a, b in zip(baseline, generated, strict=True))
            differences = compare(baseline, generated) if same_shapes else None
            success = same_shapes and expected == measured and all(d['exact'] for d in differences)
            comparison = dict(exact=success, same_shapes=same_shapes, pairs=differences,
                              speedup=base_time/seconds, purpose=purpose, tag=tag)
            record(output / f'{purpose}_{tag}_comparison.json', comparison)
            print('EOS_COMPARISON', name, json.dumps(comparison), flush=True)
            if not success:
                raise RuntimeError('Changed rollout or q after EOS-aware fusion')
            del generated
        del baseline
    record(output / 'paired.json', dict(engineering_only=True, model=name, purposes=args.purpose,
                                        files={p.name: checksum(p) for p in sorted(output.iterdir())}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=range(4), required=True)
    parser.add_argument('--seed', type=int, choices=(2026121102, 2026121103, 2026121104), default=2026121102)
    parser.add_argument('--purpose', nargs='+', choices=('reward', 'training', 'diagnostic', 'evaluation'),
                        default=['training', 'evaluation'])
    args = parser.parse_args()
    if os.environ.get('EXP002_PAIR') or len(set(args.purpose)) != len(args.purpose):
        parser.error('Expected isolated probe with distinct requested purposes')
    output = args.output.resolve()
    manifest = G03 / 'candidate.json'
    if checksum(manifest) != CANDIDATE:
        raise ValueError('Unexpected g03 release')
    for file, pin in json.loads(manifest.read_bytes())['files'].items():
        if checksum(G03 / file) != pin:
            raise ValueError(f'Changed release file {file}')
    node = int('worker' in socket.gethostname())
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=str(args.device), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    os.chdir(GATE / f'node_{node}')
    sys.path.insert(0, str(G03 / 'code'))
    output.mkdir()
    bench(output, node, args)


if __name__ == '__main__':
    main()
