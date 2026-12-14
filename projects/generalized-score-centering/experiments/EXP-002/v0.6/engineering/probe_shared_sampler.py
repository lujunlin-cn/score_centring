"""Shared 910B2 rollout engineering gate. Only the pinned author_smoke prompt.

Place this file next to fused_behavior.py, fused_rollout.py and probe_fused_rollout.py.
Run on either host with `python3 -Bu probe_shared_sampler.py NEW_OUTPUT --device 2`.
All children are isolated on one logical NPU. Each mode uses the same three
seed groups. A failed child ends the entire probe, including its siblings.
"""
import argparse
from contextlib import contextmanager, nullcontext
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time

from fused_behavior import CANDIDATE, G03, GATE, WIDTH, checksum
from probe_fused_rollout import evidence

SEEDS = (2026121102, 2026121103, 2026121104)
MODES = ('reference', 'single', 'locked', 'concurrent')
PHASES = {'reference': ('reference',), 'single': ('single',), 'shared': ('locked', 'concurrent')}
SCRIPT = Path(__file__).resolve()


def save(path, obj):
    with path.open('x', encoding='utf-8') as file:
        json.dump(obj, file, ensure_ascii=False, allow_nan=False)
        file.write('\n')


def read(path):
    return json.loads(path.read_bytes())


@contextmanager
def exclusive(path):
    """Hold one host-local lock for graph capture, decode, q transfer and grading."""
    import fcntl
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def meet(root, stage, rank, count, timeout=1200):
    if count == 1:
        return
    deadline = time.monotonic() + timeout
    (root / f'{stage}_{rank}.ready').touch(exist_ok=False)
    while any(not (root / f'{stage}_{other}.ready').exists() for other in range(count)):
        if time.monotonic() >= deadline:
            raise TimeoutError(f'{stage} missing a sampler')
        time.sleep(.02)


def check_samples(data, expected, seeds):
    if data['seeds'] != seeds or len(seeds) != 4 or len(set(seeds)) != 4:
        raise ValueError('Wrong microbatch seeds')
    outcomes = data['outcomes']
    if len(outcomes) != 8 or len(data['pairs']) != 4 or not 0 <= data['max_error'] <= 2e-6:
        raise ValueError('Incomplete sample or invalid distribution')
    for i, pair in enumerate(data['pairs']):
        lengths = [len(o['tokens']) for o in outcomes[2*i:2*i+2]]
        if pair['lengths'] != lengths or pair['steps'] != 16*((max(lengths)+15)//16):
            raise ValueError('Changed EOS boundaries')
    if expected is not None and data != expected:
        raise RuntimeError('Sampler mismatch in tokens, q hashes, EOS, reward or advantage')
    return sum(len(o['tokens']) for o in outcomes)


def worker(root, stage, rank):
    import fused_rollout
    import graph_sampling
    from build_data import rows
    from policy import DATA, MODELS, load, seed_for, torch
    from transformers import AutoTokenizer
    from verify_inputs import MANIFESTS

    meta = read(root / 'input.json')
    name = MODELS[meta['node']]
    for file in ('data_manifest.json', 'weights.json', name+'.json'):
        if checksum(DATA / file) != MANIFESTS[file]:
            raise ValueError(f'Changed manifest {file}')
    smoke = read(DATA / 'data_manifest.json')['splits']['smoke']
    tokenized = read(DATA / f'{name}.json')['splits']['smoke']
    source, prompts = DATA / 'smoke.jsonl', DATA / f'{name}_smoke.jsonl'
    if (smoke['source'] != 'author_smoke' or checksum(source) != smoke['sha256']
            or checksum(prompts) != tokenized['sha256']):
        raise ValueError('Changed smoke prompt or source')
    row, = rows(source)
    prompt, = rows(prompts)
    tokenizer = AutoTokenizer.from_pretrained(read(DATA / 'weights.json')[name]['path'], local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    model = load(name, 0, learner=False)
    if torch.npu.device_count() != 1 or tokenizer.eos_token_id != 151645:
        raise ValueError('Expected a single device and original EOS')
    count = len(SEEDS) if stage == 'shared' else 1
    subset = [SEEDS[rank]] if count == 3 else SEEDS
    generate = graph_sampling.generate if stage == 'reference' else fused_rollout.generate
    save(root / f'{stage}_{rank}_input.json', dict(pid=os.getpid(), model=name, physical=os.getenv('ASCEND_VISIBLE_DEVICES'),
            visible=os.environ['ASCEND_RT_VISIBLE_DEVICES'], seeds=subset, sid=row['semantic_id'], prompt=prompt,
            source_sha256=smoke['sha256'], prompt_sha256=tokenized['sha256'], command=sys.argv))

    def sample(mode, seed):
        bases = [seed_for(seed, 'training', row['semantic_id'], offset) for offset in range(0, 8, WIDTH)]
        start = time.monotonic()
        with exclusive(root / 'sampler.lock') if mode in ('locked', 'shared_warmup') else nullcontext():
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats(0)
            begin = time.monotonic()
            result = generate(model, tokenizer, valid, prompt, row, WIDTH, seed=seed, purpose='training')
            torch.npu.synchronize()
            end = time.monotonic()
            peak = torch.npu.max_memory_allocated(0)
            reserved = torch.npu.max_memory_reserved(0) if hasattr(torch.npu, 'max_memory_reserved') else None
        trace = evidence(result)
        del result
        path = root / f'{mode}_{seed}.json'
        facts = dict(mode=mode, seed=seed, rank=rank, pid=os.getpid(), start=start, begin=begin, end=end,
                     peak_allocated_bytes=peak, peak_reserved_bytes=reserved, trace=trace)
        save(path, facts)
        expected = read(root / f'reference_{seed}.json')['trace'] if stage != 'reference' else None
        tokens = check_samples(trace, expected, bases)
        print('VERIFIED', name, mode, rank, seed, tokens, end-begin, peak, reserved, flush=True)

    if stage != 'reference':
        sample(stage+'_warmup', subset[0])
    for mode in PHASES[stage]:
        meet(root, mode, rank, count)
        for seed in subset:
            sample(mode, seed)


def parse_cards(raw):
    cards = {}
    card = None
    for line in raw.splitlines():
        columns = [c.strip() for c in line.split('|')]
        if len(columns) < 5:
            continue
        if '910B2' in columns[1]:
            card = int(columns[1].split()[0])
            cards[card] = dict(pids=[])
        elif card is not None and re.match('[A-Fa-f0-9]{4}:', columns[2]):
            usage = re.search(r'(\d+)\s*/\s*(\d+)\s*$', columns[3])
            if usage:
                core = columns[3].split()[0]
                cards[card].update(hbm_mb=int(usage[1]), total_mb=int(usage[2]),
                                   ai_core_percent=int(core) if core.isdigit() else None)
        elif re.fullmatch(r'\d+(?:\s+\d+)?', columns[1]) and columns[2].isdigit():
            device = int(columns[1].split()[0])
            if device in cards:
                cards[device]['pids'].append(int(columns[2]))
    return cards


def monitor(root, done):
    with (root / 'devices.jsonl').open('x') as stream:
        while not done.is_set():
            observation = dict(t=time.monotonic())
            try:
                raw = subprocess.check_output(['npu-smi', 'info'], text=True, timeout=10)
                observation.update(devices=parse_cards(raw), raw=raw)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                observation.update(error=repr(error))
            print(json.dumps(observation), file=stream, flush=True)
            done.wait(1.)


def summarize(records, measurements):
    if [r['seed'] for r in records] != list(SEEDS) or len({r['mode'] for r in records}) != 1:
        raise ValueError('Missing or duplicated seed')
    mode = records[0]['mode']
    pids = {r['pid'] for r in records}
    if len(pids) != (3 if mode in ('concurrent', 'locked') else 1):
        raise ValueError('Missing independent sampler process')
    order = sorted(records, key=lambda r: r['begin'])
    if any(r['end'] <= r['begin'] or r['begin'] < r['start'] or r['peak_allocated_bytes'] <= 0 for r in records):
        raise ValueError('Invalid memory or timing observation')
    overlap = min(r['end'] for r in records) - max(r['begin'] for r in records)
    if mode == 'concurrent' and overlap <= 0:
        raise ValueError('Three simultaneous decode windows required')
    if mode != 'concurrent' and any(a['end'] > b['begin'] for a, b in zip(order, order[1:])):
        raise ValueError('Unexpected concurrent decode')
    valid_tokens = sum(len(o['tokens']) for r in records for o in r['trace']['outcomes'])
    begin, end = order[0]['begin'], max(r['end'] for r in records)
    seconds = end - begin
    worker_seconds = sum(r['end'] - r['begin'] for r in records)
    samples = [(index, card) for m in measurements if begin <= m['t'] <= end
               for index, card in m.get('devices', {}).items() if pids.intersection(card['pids']) and 'hbm_mb' in card]
    devices = {i for i, _ in samples}
    if len(devices) > 1:
        raise ValueError('Sampler processes found on different physical NPUs')
    cores = [card['ai_core_percent'] for _, card in samples if card['ai_core_percent'] is not None]
    # The serial span includes per-sample diagnostic hashing between calls. Report
    # service throughput too so this probe-only overhead is visible in the comparison.
    decode_span = seconds if mode == 'concurrent' else worker_seconds
    return dict(mode=mode, seconds=seconds, worker_seconds=worker_seconds, shared_window_s=max(0., overlap),
                valid_tokens=valid_tokens, tokens_per_second=valid_tokens/seconds, groups_per_second=3/seconds,
                decode_tokens_per_second=valid_tokens/decode_span,
                pid_matched_card=next(iter(devices), None), samples=len(samples),
                sampled_peak_hbm_mb=max((card['hbm_mb'] for _, card in samples), default=None),
                sampled_ai_core_percent=statistics.mean(cores) if cores else None,
                peak_allocated_bytes=[r['peak_allocated_bytes'] for r in records],
                peak_reserved_bytes=[r['peak_reserved_bytes'] for r in records],
                waits_s=[r['begin']-r['start'] for r in records])


def launch(root, device, stage):
    children = []
    try:
        for rank in range(len(SEEDS) if stage == 'shared' else 1):
            command = [sys.executable, '-Bu', str(SCRIPT), str(root), '--device', str(device), '--stage', stage,
                       '--rank', str(rank), '--parent', str(os.getpid())]
            with (root / f'{stage}_{rank}.log').open('xb') as log:
                children.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
        while True:
            codes = [child.poll() for child in children]
            if any(code not in (None, 0) for code in codes):
                raise RuntimeError(f'{stage} failed with exit codes {codes}')
            if all(code == 0 for code in codes):
                return
            time.sleep(.1)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def supervisor(root, node, device):
    root.mkdir()
    files = [SCRIPT, *(SCRIPT.with_name(name + '.py') for name in ('fused_behavior', 'fused_rollout', 'probe_fused_rollout'))]
    save(root / 'input.json', dict(phase='author_smoke', node=node, device=device, host=socket.gethostname(),
         seeds=SEEDS, g03=CANDIDATE, command=sys.argv, started=datetime.now(timezone.utc).isoformat(),
         code={file.name: checksum(file) for file in files}))
    done = threading.Event()
    watcher = threading.Thread(target=monitor, args=(root, done), daemon=True)
    watcher.start()
    try:
        for stage in PHASES:
            print('START', stage, flush=True)
            launch(root, device, stage)
        done.set()
        watcher.join()
        readings = [json.loads(line) for line in (root / 'devices.jsonl').read_text().splitlines()]
        reference = [read(root / f'reference_{seed}.json')['trace'] for seed in SEEDS]
        reports = {}
        for mode in MODES:
            records = [read(root / f'{mode}_{seed}.json') for seed in SEEDS]
            if [row['trace'] for row in records] != reference:
                raise ValueError('Frozen evidence changed across modes')
            reports[mode] = summarize(records, readings)
            print('EOS_GATE', json.dumps(reports[mode]), flush=True)
        ratio = reports['concurrent']['tokens_per_second']/reports['locked']['tokens_per_second']
        compare = reports['concurrent']['decode_tokens_per_second']/reports['locked']['decode_tokens_per_second']
        save(root / 'paired.json', dict(engineering_only=True, reports=reports, concurrent_over_locked=ratio,
             decode_concurrent_over_locked=compare,
             files={f.name: checksum(f) for f in sorted(root.iterdir()) if f.is_file()}))
    except BaseException as exc:
        save(root / 'failure.json', dict(error=repr(exc), time=datetime.now(timezone.utc).isoformat()))
        raise
    finally:
        done.set()
        watcher.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, required=True, choices=range(4))
    parser.add_argument('--stage', choices=PHASES)
    parser.add_argument('--rank', type=int)
    parser.add_argument('--parent', type=int)
    args = parser.parse_args()
    if os.environ.get('EXP002_PAIR'):
        parser.error('Expected isolated probe')
    root = args.output.resolve()
    node = int('worker' in socket.gethostname())
    manifest = G03 / 'candidate.json'
    if checksum(manifest) != CANDIDATE:
        raise ValueError('Unexpected g03 release')
    for file, pin in json.loads(manifest.read_bytes())['files'].items():
        if checksum(G03 / file) != pin:
            raise ValueError(f'Changed g03 file {file}')
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=str(args.device), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if args.stage:
        if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), 'Cannot bind child to parent')
        meta = read(root / 'input.json')
        if (args.parent != os.getppid() or args.rank not in range(3 if args.stage == 'shared' else 1)
                or meta['device'] != args.device or meta['host'] != socket.gethostname() or meta['node'] != node
                or meta['seeds'] != list(SEEDS) or meta['g03'] != CANDIDATE
                or any(checksum(SCRIPT.with_name(file)) != pin for file, pin in meta['code'].items())):
            raise RuntimeError('Wrong probe coordinator, worker or code')
        os.chdir(GATE / f'node_{node}')
        sys.path.insert(0, str(G03 / 'code'))
        worker(root, args.stage, args.rank)
    else:
        def stop(signum, frame):
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGALRM, stop)
        end = datetime(2026, 12, 14, 7, tzinfo=timezone.utc)
        remaining = (end - datetime.now(timezone.utc)).total_seconds()
        if remaining <= 0:
            raise TimeoutError('Optimization window ended')
        signal.setitimer(signal.ITIMER_REAL, min(remaining, 7200.))
        supervisor(root, node, args.device)


if __name__ == '__main__':
    main()
