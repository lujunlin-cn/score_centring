"""CPU forensics for one-step author_smoke Qwen3-0.6B checkpoints.

Deploy beside single_training.py and probe_paired_step.py. Pass the single-host
stage (e.g. .../engineering-single-20261214/tr01) and a NEW output directory.
The default reference is the paired06-tri-01 engineering run. Only a matching
restored FP32 master, BF16 projection, optimizer and SGD receipt compare equal.
Exit 1 preserves all differences or missing artifacts; this never repairs a run.
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys

import torch

from single_training import DEFAULT_CODE, SEEDS, archived_match, resolve_reference, schedule


MODEL = 'Qwen3-0.6B'
ARMS = ('A', 'B')
HISTORY = Path('/root/work/filestorage/ckpt/exp002-v06/engineering-paired-step/paired06-tri-01')


def read(path):
    return json.loads(path.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def journal(folder, seed):
    from build_data import digest, encode, sha
    paired = (folder/'engineering_summary.json').is_file()
    config = read(folder/('run_manifest.json' if paired else 'input.json'))
    plan = read(folder/'schedule.json')
    expected = dict(engineering_only=True, model=MODEL, seed=seed, width=2, split='author_smoke',
                    groups=8, arms=list(ARMS))
    require(all(config[k] == v for k, v in expected.items()) and plan == schedule(seed, [plan[0]]),
            f'Unexpected pressure configuration in {folder}')
    log = folder/'logs/update_01.json'
    update = read(log)
    index = folder/'checkpoints/step_01.json'
    entries = read(index)
    require(list(entries) == list(update['arms']) == list(ARMS) and update['seed'] == seed
            and update['model'] == MODEL and update['prompt_groups'] == 8 and update['responses'] == 64,
            f'Unexpected update or incomplete checkpoint in {folder}')
    pins = [sha(folder/f'logs/group_{pos:03d}.json') for pos in range(8)]
    require(pins == update['groups_sha256'], f'Changed group journal in {folder}')
    if paired:
        prior = read(folder/'engineering_summary.json')
        require(prior['checkpoint_index_sha256'] == sha(index) and prior['update_sha256'] == sha(log),
                'Historical checkpoint or update index changed')
    return dict(folder=folder, paired=paired, identity=digest(encode([config, plan])),
                schedule=plan, update=update, update_sha256=sha(log), index=entries, index_sha256=sha(index))


def restore(case, arm, model):
    from recovery_gate import TrialLearner, tensor_digest
    folder = case['folder']
    entry = case['index'][arm]
    metadata = dict(identity=case['identity'], step=1, arm=arm, traces=[case['update_sha256']])
    require(entry['metadata'] == metadata and re.fullmatch(rf'step_01_[a-f0-9]{{32}}/{arm}\.pt', entry['path']),
            f'Checkpoint identity or path mismatch for {folder}/{arm}')
    path = folder/'checkpoints'/entry['path']
    # TrialLearner.restore checks the file SHA-256 before loading the tensor file.
    # Compare the projected state with the serialized state and with the journal.
    learner = TrialLearner(model)
    initial_sgd = learner.optimizer.state_dict()
    learner.restore(path, entry['sha256'], metadata)
    saved = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    require(saved['optimizer'] == learner.optimizer.state_dict() == initial_sgd,
            f'Unexpected SGD settings or optimizer state in {path}')
    master = tensor_digest(learner.master)
    bf16 = tensor_digest(dict(learner.model.named_parameters()))
    require(master == tensor_digest(saved['master']) and bf16 == entry['bf16'], f'Restore mismatch in {path}')
    if case['paired']:
        receipt = read(folder/'engineering_summary.json')['arms'][arm]['recovery']
        require(receipt['optimizer_verified'] and receipt['verified_groups'] == 8
                and receipt['master_sha256'] == master and receipt['bf16_sha256'] == bf16
                and receipt['checkpoint_sha256'] == entry['sha256'], 'Changed historical recovery receipt')
    elif (folder/'restored.json').is_file():
        receipt = read(folder/'restored.json')
        require(receipt['optimizer_verified'] and receipt['master_sha256'][arm] == master
                and receipt['bf16_sha256'][arm] == bf16, 'Changed single-host recovery receipt')
    info = dict(path=str(path), checkpoint_sha256=entry['sha256'], index_sha256=case['index_sha256'],
                update_sha256=case['update_sha256'], master_sha256=master, bf16_sha256=bf16,
                cpu_restore_verified=True, optimizer=saved['optimizer'], step=case['update']['arms'][arm])
    return info, saved['master']


def distance(first, second):
    # Monotone IEEE-754 rank with the two signed zero encodings at rank zero.
    def rank(values):
        bits = values.view(torch.int32).long()
        return torch.where(bits < 0, -(bits & 0x7fffffff), bits)
    return (rank(first)-rank(second)).abs()


def differences(old, new):
    require(list(old) == list(new), 'Parameter order mismatch')
    changed = {}
    for key, before in old.items():
        after = new[key]
        require(before.shape == after.shape and before.dtype == after.dtype == torch.float32,
                f'Expected matching FP32 parameter {key}')
        entries = []
        count = largest_ulp = 0
        max_abs = squared = 0.
        # Bound scratch space for the 151936 by 1024 tied vocabulary matrix.
        size = 1 << 20
        for offset in range(0, before.numel(), size):
            a = before.reshape(-1)[offset:offset+size]
            b = after.reshape(-1)[offset:offset+size]
            require(torch.isfinite(a).all() and torch.isfinite(b).all(), f'Nonfinite master {key}')
            indices = (a.view(torch.int32) != b.view(torch.int32)).nonzero().flatten()
            if not len(indices):
                continue
            count += len(indices)
            x, y = a[indices], b[indices]
            ulps = distance(x, y)
            delta = (x.double()-y.double()).abs()
            largest_ulp = max(largest_ulp, int(ulps.max()))
            max_abs = max(max_abs, float(delta.max()))
            squared += float(delta.square().sum())
            for j in range(min(6-len(entries), len(indices))):
                pos = torch.unravel_index(indices[j]+offset, before.shape)
                entries.append(dict(pos=list(map(int, pos)), old=x[j].item(), new=y[j].item(),
                                    abs=delta[j].item(), ulp=ulps[j].item()))
        if count:
            changed[key] = dict(count=count, abs_max=max_abs, l2=math.sqrt(squared),
                                max_ulp=largest_ulp, entries=entries)
    return changed


def compare(before, after, seed, arm, model):
    old, first = restore(before, arm, model)
    new, second = restore(after, arm, model)
    diffs = differences(first, second)
    exact = old['master_sha256'] == new['master_sha256']
    require(exact == (not diffs), 'Tensor comparison and master SHA-256 disagree')
    bf16 = old['bf16_sha256'] == new['bf16_sha256']
    optimizer = old['optimizer'] == new['optimizer']
    scalars = old['step'] == new['step']
    return dict(seed=seed, arm=arm, reference=old, candidate=new, fp32_equal=exact, bf16_equal=bf16,
                optimizer_equal=optimizer, sgd_equal=scalars, count=sum(x.numel() for x in first.values()),
                changed=sum(d['count'] for d in diffs.values()), differences=diffs,
                exact=exact and bf16 and optimizer and scalars)


def check_inputs(before, after):
    from build_data import digest, encode
    require(before['schedule'] == after['schedule'], 'Mismatched schedules')
    q, tokens = [], 0
    for i in range(8):
        key = f'group_{i:03d}.json'
        trace = read(after['folder']/'logs'/key)
        parts = read(after['folder']/'pairs'/key)
        archived_match(before['folder'], i, trace, parts)
        require(parts['trace'] == after['update']['groups_sha256'][i], 'Unexpected receipt digest')
        q.append(trace['q_sha256'])
        tokens += trace['valid_tokens']
    for case in (before, after):
        require(case['update']['q_sha256'] == digest(encode(q)) and case['update']['valid_tokens'] == tokens
                and all(a['valid_tokens'] == tokens for a in case['update']['arms'].values()),
                'Checkpoint journal q or token denominator changed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path, help='Single-host stage directory containing seed subdirectories')
    parser.add_argument('output', type=Path, help='Create a new evidence directory')
    parser.add_argument('--reference', type=Path, default=HISTORY)
    parser.add_argument('--code', type=Path, default=DEFAULT_CODE)
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Duplicate seed')
    sys.path.insert(1, str(args.code.resolve()))
    from build_data import record, sha, validate_model
    from transformers import Qwen3ForCausalLM
    pin = read(args.code/'model_pins.json')[0]
    require(Path(pin['path']).name == MODEL, 'Expected Qwen3-0.6B')
    validate_model(pin)
    torch.set_num_threads(4)
    model = Qwen3ForCausalLM.from_pretrained(pin['path'], local_files_only=True, dtype=torch.bfloat16,
                                            attn_implementation='eager').cpu().eval()
    args.output.mkdir(parents=True, exist_ok=False)
    files = {}
    exact = True
    for seed in args.seeds:
        try:
            reference = resolve_reference(args.reference, MODEL, seed)
            before = journal(reference, seed)
            after = journal(args.stage/str(seed), seed)
            check_inputs(before, after)
        except Exception as exc:
            path = args.output/f'{seed}-input.json'
            record(path, dict(seed=seed, exact=False, error=repr(exc)))
            files[path.name] = sha(path)
            exact = False
            print('INPUT_FAILED', seed, repr(exc), flush=True)
            continue
        for arm in ARMS:
            try:
                result = compare(before, after, seed, arm, model)
            except Exception as exc:
                result = dict(seed=seed, arm=arm, exact=False, error=repr(exc))
            path = args.output/f'{seed}-{arm}.json'
            record(path, result)
            files[path.name] = sha(path)
            exact = exact and result['exact']
            print('COMPARE', seed, arm, result['exact'], result.get('changed'), result.get('error'), flush=True)
    record(args.output/'summary.json', dict(exact=exact, code_sha256=sha(Path(__file__)), files=files,
           reference=str(args.reference), stage=str(args.stage), seeds=list(args.seeds), torch=str(torch.__version__)))
    return 0 if exact else 1


if __name__ == '__main__':
    sys.exit(main())
