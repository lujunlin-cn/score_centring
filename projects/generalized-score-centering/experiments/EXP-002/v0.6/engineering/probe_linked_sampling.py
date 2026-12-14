"""Isolated Ascend comparison of KV copies, section argument reuse and host transfer.

    python3 -Bu probe_linked_sampling.py NEW_FOLDER --device 2 --modes linked slots copy stream

All comparisons use the same verified author_smoke reference. First capture is
measured separately. The timed repeat reverses the order of the variants.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import socket
import statistics
import sys
import time

from probe_block_reference import CANDIDATE, G03, WIDTH, bind, checksum

SEEDS = (2026121102, 2026121103, 2026121104)
MODES = ('linked', 'slots', 'copy', 'stream', 'verl')


def read(path):
    return json.loads(path.read_bytes())


def workload(config, prompt, pairs):
    """Logical writes and host dispatches, distinct from measured accelerator bandwidth."""
    layers = config.num_hidden_layers
    decoded = max(p['steps'] for p in pairs)-1
    kv_bytes = 2 * 8 * config.num_key_value_heads * config.head_dim * 2 * layers
    cat = kv_bytes * (decoded*len(prompt) + decoded*(decoded+1)//2)
    slots = kv_bytes * (decoded+len(prompt))
    copies = 3*layers*decoded
    return dict(prompt_tokens=len(prompt), decode_steps=decoded, layers=layers,
                original_graph_input_copies=(2+4*layers)*decoded,
                linked_graph_input_copies=(2+layers)*decoded, avoided_copy_calls=copies,
                original_kv_cat_calls=2*layers*decoded, slot_append_calls=layers*decoded,
                logical_kv_cat_output_gib=cat/(1 << 30), logical_slot_write_gib=slots/(1 << 30),
                full_fp32_q_d2h_gib=sum(p['steps'] for p in pairs)*WIDTH*config.vocab_size*4/(1 << 30))


def compare(trace, expected, seeds):
    if len(set(seeds)) != 4 or trace['seeds'] != seeds or len(trace['outcomes']) != 8 or len(trace['pairs']) != 4:
        raise RuntimeError('Incomplete group or changed independent RNG offsets')
    for i, pair in enumerate(trace['pairs']):
        lengths = [len(t['tokens']) for t in trace['outcomes'][i*WIDTH:(i+1)*WIDTH]]
        if (pair['lengths'] != lengths or not 1 <= min(lengths) <= max(lengths) <= 1024
                or pair['steps'] != 16*((max(lengths)+15)//16)):
            raise RuntimeError('Changed EOS boundary or truncation')
    if not 0 <= trace['max_error'] <= 2e-6:
        raise RuntimeError('Invalid full-vocabulary row')
    if trace != expected:
        raise RuntimeError('Token, full FP32 q, EOS, reward, advantage or seed evidence changed')
    return sum(len(row['tokens']) for row in trace['outcomes'])


def summary(results, modes):
    rows = {}
    for mode in modes:
        measured = [row for row in results if row['mode'] == mode and row['pass_index'] > 0]
        if not measured or any(not 0 < row['seconds'] < math.inf for row in measured):
            raise ValueError('Missing measured repeat')
        rows[mode] = dict(median_s=statistics.median(row['seconds'] for row in measured),
                          tokens_per_s=sum(row['tokens'] for row in measured)/sum(row['seconds'] for row in measured),
                          repeats=len(measured), peak_gib=max(row['peak_gib'] for row in measured))
    for row in rows.values():
        row['speedup_vs_current'] = rows['current']['median_s']/row['median_s']
    return rows


def run(output, args, node):
    from transformers import AutoTokenizer
    from build_data import record, rows
    import fused_rollout
    import linked_sampling
    from policy import DATA, MODELS, load, torch, seed_for
    from probe_fused_rollout import evidence
    from verify_inputs import MANIFESTS
    name = MODELS[node]
    for file in ('data_manifest.json', 'weights.json', f'{name}.json'):
        if checksum(DATA/file) != MANIFESTS[file]:
            raise ValueError(f'Changed manifest {file}')
    split = read(DATA/'data_manifest.json')['splits']['smoke']
    rendered = read(DATA/f'{name}.json')['splits']['smoke']
    if (split['source'] != 'author_smoke' or checksum(DATA/'smoke.jsonl') != split['sha256']
            or checksum(DATA/f'{name}_smoke.jsonl') != rendered['sha256']):
        raise ValueError('Changed smoke data or tokenizer input')
    row, = rows(DATA/'smoke.jsonl')
    prompt, = rows(DATA/f'{name}_smoke.jsonl')
    seed = SEEDS[args.index]
    seeds = [seed_for(seed, args.purpose, row['semantic_id'], offset) for offset in range(0, 8, WIDTH)]
    modes = ['current', *args.modes]
    if 'verl' in modes:
        from verl.utils.activation_offload import SynchronizedGroupOffloadHandler
        if not callable(SynchronizedGroupOffloadHandler.offload):
            raise RuntimeError('Missing veRL pinned offload method')
    archive = G03.parents[1]/f'gsc14-shared-{node}-01'/f'reference_{seed}.json'
    expected = read(archive)['trace'] if args.purpose == 'training' else None
    tokenizer = AutoTokenizer.from_pretrained(read(DATA/'weights.json')[name]['path'], local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    model = load(name, 0, learner=False)
    if tokenizer.eos_token_id != 151645 or torch.npu.device_count() != 1:
        raise ValueError('Expected one device and the pinned EOS')
    record(output/'input.json', dict(engineering_only=True, training_updates=0, command=sys.argv,
           model=name, device=args.device, host=socket.gethostname(), g03=CANDIDATE, seed=seed, seeds=seeds,
           modes=modes, smoke_sha256=split['sha256'], prompt=prompt, semantic_id=row['semantic_id'],
           archive_sha256=checksum(archive) if expected is not None else None,
           started=datetime.now(timezone.utc).isoformat(),
           code={p.name: checksum(p) for p in sorted(Path(__file__).resolve().parent.glob('*.py'))}))
    results = []
    for iteration in range(args.repeats+1):
        order = modes if iteration % 2 == 0 else list(reversed(modes))
        for mode in order:
            stats = {}
            generate = fused_rollout.generate if mode == 'current' else linked_sampling.generate
            options = {} if mode == 'current' else dict(mode=mode, statistics=stats)
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats(0)
            start = time.monotonic()
            result = generate(model, tokenizer, valid, prompt, row, WIDTH, seed=seed, purpose=args.purpose, **options)
            torch.npu.synchronize()
            elapsed = time.monotonic()-start
            peak = torch.npu.max_memory_allocated(0)
            if mode == 'verl' and not stats['verl_offload']:
                raise RuntimeError('veRL offload was not used on the device')
            trace = evidence(result)
            del result
            if expected is None:
                expected = trace
            file = output/f'pass_{iteration}_{mode}.json'
            record(file, dict(mode=mode, seconds=elapsed, peak_bytes=peak, trace=trace, detail=stats))
            count = compare(trace, expected, seeds)
            row_time = dict(mode=mode, pass_index=iteration, seconds=elapsed, peak_gib=peak/(1 << 30),
                            tokens=count, tokens_per_s=count/elapsed, detail=stats, exact=True)
            results.append(row_time)
            print('LINKED_MEASURED', name, iteration, json.dumps(row_time, allow_nan=False), flush=True)
            if iteration == 0 and mode == 'current':
                estimate = workload(model.config, prompt, trace['pairs'])
                record(output/'workload.json', estimate)
                print('LOGICAL_WORKLOAD', json.dumps(estimate), flush=True)
    report = summary(results, modes)
    record(output/'summary.json', dict(engineering_only=True, training_updates=0, model=name,
           reference='g03 width-two archive' if args.purpose == 'training' else 'current fused sampler',
           measurements=results, summary=report, workload=estimate, finished=datetime.now(timezone.utc).isoformat(),
           files={p.name: checksum(p) for p in sorted(output.iterdir()) if p.is_file()}))
    print('LINKED_SUMMARY', json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, required=True, choices=range(4))
    parser.add_argument('--modes', choices=MODES, nargs='+', default=['linked', 'slots'])
    parser.add_argument('--index', type=int, choices=range(3), default=0)
    parser.add_argument('--purpose', choices=('training', 'diagnostic', 'evaluation'), default='training')
    parser.add_argument('--repeats', type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    if len(set(args.modes)) != len(args.modes):
        parser.error('Duplicate modes')
    output = args.output.resolve()
    node = bind(args.device, 'A')
    output.mkdir()
    try:
        run(output, args, node)
    except BaseException as exc:
        with (output/'failure.json').open('x', encoding='utf-8') as stream:
            json.dump(dict(error=repr(exc), time=datetime.now(timezone.utc).isoformat()), stream)
        raise


if __name__ == '__main__':
    main()
