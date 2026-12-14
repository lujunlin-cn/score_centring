"""Freeze the exact dual-node gate evidence before running the six seed cases."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import importlib.metadata
import math
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys
import time
import uuid

from build_data import CORPUS, MODELS, STORAGE, digest, encode, rows, sha, validate_model
from policy import load, torch
from preflight_2x4 import STAGES, local_pairs
from preflight_8card import ROOT, jobs_for, verify_gradients
from reward_gate import arms, summarize
from training import SEEDS, publish, read, train
from verify_case import check_case
from validate_8card_plan import validate_2x4
from verify_inputs import MANIFESTS, verify_inputs, verify_matrix

WORK = STORAGE / 'ckpt/exp002-v06'
GATED_FILES = ('build_data.py', 'policy.py', 'parity.py', 'gradient_gate.py', 'objective.py', 'reward_gate.py',
               'recovery_gate.py', 'preflight_2x4.py', 'preflight_8card.py', 'verify_inputs.py',
               'countdown.py', 'interfaces.py', 'merge_parity.py', 'validate_8card_plan.py', 'model_pins.json', 'input_pins.json')


def source_files():
    files = [*ROOT.glob('code/*.py'), *ROOT.glob('code/*.json'), ROOT / 'spec_v0_6.md',
             ROOT / 'protocol_freeze.md', ROOT / 'device_plan_2x4.json', ROOT / 'launch_2x4_preflight.sh',
             ROOT / 'launch_experiment.sh']
    return {file.relative_to(ROOT).as_posix(): sha(file) for file in sorted(files)}


def check_relative(stats, reference):
    if (stats['columns'] != ['l2', 'reference_l2', 'delta_l2', 'max_abs']
            or stats['data'].keys() != reference['data'].keys() or stats['tensors'] != len(stats['data'])
            or stats['elements'] != reference['elements']):
        raise ValueError('Missing gradient tensors')
    for name, row in stats['data'].items():
        if (len(row) != 4 or any(not 0 <= v < math.inf for v in row)
                or not math.isclose(row[1], reference['data'][name][0], rel_tol=1e-6)):
            raise ValueError('Inconsistent tensor reference')
    denominator = math.hypot(*(v[1] for v in stats['data'].values()))
    if not 0 < denominator < math.inf:
        raise ValueError('Gradient reference has no finite norm')
    relative = math.hypot(*(v[2] for v in stats['data'].values())) / denominator
    if relative > .015625 or not math.isclose(relative, stats['rel_l2'], rel_tol=1e-12):
        raise ValueError('Gradient disagreement')


def check_short(root, gradients, name, node):
    raw = read(root / 'parity/merged' / f'{name}_8.json')
    for length, suffix in [(3, 'short'), (8, 'short_8')]:
        baseline = read(gradients / f'{name}_A_{suffix}.json')
        for arm in arms(name):
            evidence = read(gradients / f'{name}_{arm}_{suffix}.json')
            if (evidence['tokens'] != raw['ids'][:length] or evidence['length'] != length
                    or not re.fullmatch('[a-f0-9]{64}', evidence['q_sha256'])
                    or evidence['q_sha256'] != baseline['q_sha256']
                    or evidence['q_sha256'] != raw['short_q'][str(length)]):
                raise ValueError('Short sample failed provenance check')
            check_relative(evidence['prefix'], evidence['cached'])
            if arm == 'B':
                check_relative(evidence['cached'], baseline['cached'])


def verify_gates(root, tokenizers):
    data = CORPUS / 'data'
    verify_inputs(data)
    plan = validate_2x4(ROOT / 'device_plan_2x4.json')
    summary = read(root / 'run_manifest.json')
    if (summary['status'] != 'GATES_PASSED' or summary['run_id'] != root.name
            or summary['passed'] != list(STAGES) or summary['training_updates'] != 0):
        raise RuntimeError('Missing four-stage preflight approval')
    matrix = verify_matrix(root / 'parity/merged', data)
    rewards = read(root / 'reward_summary.json')
    recovered = read(root / 'checkpoint_manifest.json')
    widths = {}
    hosts = []
    environments = []
    versions = source_files()
    for node, name in enumerate(MODELS):
        folder = root / f'node_{node}'
        state = read(folder / 'run_manifest.json')
        hosts.append(state['host'])
        identity = digest(encode([root.name, state['code'], MANIFESTS, plan]))
        if (state['status'] != 'NODE_PASSED' or state['model'] != name or state['node'] != node
                or state['passed'] != ['prepare', 'parity_files', *STAGES] or state['inputs'] != MANIFESTS
                or state['instance'] != summary['instances'][node] or state['peer_id'] != summary['instances'][1-node]
                or state['identity'] != identity or identity != summary['identity'] or state['plan'] != plan):
            raise RuntimeError('Preflight provenance mismatch')
        for filename in [*(f'code/{k}' for k in GATED_FILES), 'code/graph_sampling.py',
                         'code/parallel_sampling.py', 'code/kv_replay.py', 'spec_v0_6.md', 'protocol_freeze.md',
                         'device_plan_2x4.json', 'launch_2x4_preflight.sh']:
            if state['code'][filename] != versions[filename]:
                raise RuntimeError(f'Changed gated code {filename}')
        pairs = local_pairs(plan, node)
        envs = [read(folder / job['folder'] / 'environment.json') for job in jobs_for('parity', pairs)]
        if (envs[0] != envs[1] or envs[0]['python'] != state['python'] or envs[0]['os'] != state['system']
                or (envs[0]['sampler'], envs[0]['learner']) != (0, 1)):
            raise ValueError('Preflight environment differs within node')
        environments.append(envs[0])
        jobs = list(jobs_for('gradient', pairs))
        widths.update(verify_gradients(folder, jobs, matrix))
        gradients = folder / jobs[0]['folder']
        check_short(root, gradients, name, node)
        groups = [read(file) for file in folder.glob('reward/pair_*/group_[0-9][0-9].json')]
        prompts = rows(data / f'{name}_validation.jsonl')
        if any(group['prompt'] != prompts[group['index']] or group['batch'] != widths[name] for group in groups):
            raise RuntimeError('Preflight group mismatch')
        actual = summarize(name, groups, rows(data / 'validation.jsonl'), tokenizers[name])
        if not actual['passed'] or actual != rewards[name]:
            raise RuntimeError('Reward gate failed')
        recovery = folder / next(jobs_for('recovery', pairs, widths))['folder']
        info = read(recovery / 'summary.json')
        if (info != recovered[name] or info['replayed_after_restore'] != 8
                or set(info['arms']) != set(arms(name)) or len(info['token_counts']) != 8):
            raise RuntimeError('Incomplete SGD or replay evidence')
        for arm, item in info['arms'].items():
            if (sha(recovery / f'{arm}.pt') != item['sha256'] or not 0 < item['step']['delta_l2'] < math.inf
                    or item['step']['valid_tokens'] != sum(info['token_counts'])):
                raise RuntimeError('Recovery gate failed')
    if len(set(hosts)) != 2:
        raise RuntimeError('Expected independent nodes')
    return dict(gate=root.name, identity=summary['identity'], widths=widths, hosts=hosts, environments=environments,
                artifacts={name: sha(root / name) for name in ('run_manifest.json', 'reward_summary.json',
                                                               'checkpoint_manifest.json', 'parity/merged/summary.json')})


def runtime_packages(parallel=False):
    packages = {dist: importlib.metadata.version(dist) for dist in ('torch', 'torch-npu', 'numpy', 'transformers')}
    if parallel:
        # Ascend installations can expose the triton module under a different distribution name.
        import triton
        packages['triton'] = triton.__version__
    return packages


def settings(args, evidence, *, parallel=False):
    release = ROOT / 'release.json'
    files = source_files()
    if (sha(release) != args.release_sha256 or read(release) != dict(commit=args.commit, files=files)
            or not args.commit.strip('0')):
        raise RuntimeError('Git release does not match deployed source')
    commands = [[str(ROOT / 'launch_experiment.sh'), '--gates', args.gates, '--run-id', args.run_id,
                 '--commit', args.commit, '--release-sha256', args.release_sha256, '--node', str(i)] for i in (0, 1)]
    if recovery_pin := evidence.get('provenance', {}).get('recovery_freeze'):
        for command in commands:
            command.extend(['--recovery-freeze-sha256', recovery_pin])
    freeze = dict(protocol='EXP-002/v0.6', git=args.commit, code=files, inputs=MANIFESTS,
                release_sha256=args.release_sha256, commands=commands, devices='0,1',
                gates=evidence, seeds=list(SEEDS), models=list(MODELS), updates=64, groups_per_step=8,
                samples_per_group=8, max_tokens=1024, sampling='multinomial', temperature=1.,
                optimizer='SGD', lr=0.01, momentum=0., weight_decay=0., clipping=1.,
                advantage='group centered 2R-1, R in {0,1}', normalization='global valid response tokens',
                sampler='frozen q0', precision='BF16 model, FP32 gradient sums and master',
                behavior_decode='g03 graph sections, HF eager dynamic attention, width 2',
                learner_replay='g03 full differentiable KV prefixes, BF16 bit checks',
                evaluation_decode='HF eager incremental',
                backward_intervals=8, ht_intervals=4, bootstrap=1000, threshold=0.05)
    if parallel:
        from accelerated_learner import plan as learner_plan
        from fused_rollout import BATCH, PAIRS, WIDTH
        from parallel_cases import plan as case_plan
        schedule, learner = case_plan(), learner_plan()
        if (evidence['widths'] != {model: 2 for model in MODELS} or learner['width'] != 2
                or (WIDTH, PAIRS, BATCH) != (2, 4, freeze['samples_per_group'])
                or learner['backward_intervals'] != freeze['backward_intervals']):
            raise RuntimeError('Parallel execution requires width-two evidence and matching replay intervals')
        roles = dict(sampler=0, learners_by_seed={str(seed): i for i, seed in enumerate(SEEDS, 1)})
        if schedule['visible'] != [f'0,{i}' for i in roles['learners_by_seed'].values()]:
            raise RuntimeError('Changed sampler and learner assignment')
        freeze.update(devices='0,1,2,3', parallel_cases=schedule, accelerated_learner=learner,
                      packages=runtime_packages(parallel=True), microbatch_width=WIDTH,
                      fused_microbatches=PAIRS, device_roles=roles,
                      behavior_decode='fused_rollout.generate', learner_replay='accelerated_learner.replay',
                      evaluation_decode='training.rollout(sample_group=fused_rollout.generate)',
                      diagnostic_decode='training.rollout(sample_group=fused_rollout.generate)')
    return freeze


def run_case(root, freeze, name, seed, tokenizer):
    from diagnostics import evaluate
    case = root / name / str(seed)
    logs = case / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    evidence = freeze['gates']
    config = dict(model=name, seed=seed, width=evidence['widths'][name],
                  execution_sha256=sha(root / 'execution_freeze.json'), arms=list(arms(name)))
    publish(case / 'run_manifest.json', config)
    if (case / 'outcome.json').exists():
        check_case(case)
        return
    sampler = load(name, 0)
    valid = set(tokenizer.get_vocab().values())
    checkpoints = train(case, sampler, tokenizer, valid, config)
    torch.npu.empty_cache()
    results = evaluate(case, sampler, tokenizer, valid, config, checkpoints)
    outcome = dict(status='MEASURED', conditions=list(results),
            checkpoints=sha(case / 'checkpoint_manifest.json'), updates=64, responses=4096,
            measurements={k: sha(case / 'verification' / k / 'summary.json') for k in results})
    check_case(case, outcome)
    publish(case / 'outcome.json', outcome)


def validate_tokenizer(data, model, tokenizer):
    from interfaces import messages
    manifest = read(data / f'{model}.json')
    if (tokenizer.eos_token_id != 151645 or manifest['eos'] != tokenizer.eos_token_id
            or tokenizer.convert_tokens_to_ids('<|im_end|>') != tokenizer.eos_token_id
            or digest(tokenizer.chat_template.encode()) != manifest['template_sha256']):
        raise RuntimeError(f'Changed tokenizer configuration for {model}')
    prompts = [messages('D', row) for row in rows(data / 'smoke.jsonl')]
    actual = tokenizer.apply_chat_template(prompts, tokenize=True, add_generation_prompt=True,
                                           enable_thinking=False, return_dict=False)
    if not actual or actual != rows(data / f'{model}_smoke.jsonl'):
        raise RuntimeError(f'Changed smoke tokenization for {model}')


def prepare(args, root, *, parallel=False):
    from transformers import AutoTokenizer
    os.chdir(CORPUS)
    data = CORPUS / 'data'
    pins = read(ROOT / 'code/model_pins.json')
    weights = read(data / 'weights.json')
    name = MODELS[args.node]
    required_models = MODELS if parallel else (name,)
    for model in required_models:
        selected, = [pin for pin in pins if Path(pin['path']).name == model]
        if validate_model(selected) != weights[model]:
            raise RuntimeError(f'Model changed after preflight for {model}')
    tokenizers = {n: AutoTokenizer.from_pretrained(weights[n]['path'], local_files_only=True) for n in MODELS}
    if parallel:
        for model in MODELS:
            validate_tokenizer(data, model, tokenizers[model])
    from verified_g03 import verify_gates as verify_completed_g03
    gate_root = WORK / 'workspaces' / args.gates
    if args.recovery_freeze_sha256:
        from continue_recovery import validate_result
        evidence = validate_result(gate_root, tokenizers, args.recovery_freeze_sha256)
    else:
        evidence = verify_completed_g03(gate_root, tokenizers)
    if evidence['hosts'][args.node] != socket.gethostname():
        raise RuntimeError('Wrong execution host')
    freeze = settings(args, evidence, parallel=parallel)
    expected = evidence['environments'][args.node]
    packages = freeze['packages'] if parallel else runtime_packages()
    actual = dict(command=sys.argv, host=socket.gethostname(), system=platform.platform(), python=sys.version,
                  packages=packages, devices=os.environ['ASCEND_RT_VISIBLE_DEVICES'], freeze=digest(encode(freeze)))
    required = {'--gates': args.gates, '--run-id': args.run_id, '--commit': args.commit,
                '--release-sha256': args.release_sha256, '--node': str(args.node)}
    argv = list(sys.argv[1:])
    positions = {argv[i]: argv[i + 1] for i in range(len(argv)-1) if argv[i].startswith('--')}
    if parallel and (argv != freeze['commands'][args.node][1:] or os.environ.get('EXP002_PAIR')):
        raise RuntimeError('Parallel coordinator requires the exact frozen command and all four devices')
    if (any(expected['versions'].get(k) != v for k, v in packages.items()
            if k != 'triton' or k in expected['versions']) or actual['devices'] != freeze['devices']
            or expected['python'] != sys.version or expected['os'] != actual['system']
            or any(positions.get(key) != value for key, value in required.items())):
        raise RuntimeError('Invocation or runtime differs from gate')
    publish(root / f'environment_{args.node}.json', actual)
    peer_path = root / f'environment_{1-args.node}.json'
    deadline = time.monotonic()+1800
    while not peer_path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError('Missing environment on peer node')
        time.sleep(5)
    peer = read(peer_path)
    if (peer['host'] != evidence['hosts'][1-args.node] or peer['freeze'] != actual['freeze']
            or peer['command'][1:] != freeze['commands'][1-args.node][1:] or peer['packages'] != packages
            or peer['devices'] != freeze['devices']):
        raise RuntimeError('Peer runtime mismatch')
    return freeze, tokenizers[name]


def run(args, root, freeze, tokenizer):
    name = MODELS[args.node]
    if args.node == 1:
        for seed in SEEDS:
            check_case(root / MODELS[0] / str(seed))
    publish(root / 'execution_freeze.json', freeze)
    for seed in SEEDS:
        run_case(root, freeze, name, seed, tokenizer)
        torch.npu.empty_cache()
    if args.node == 1:
        from aggregate import aggregate
        aggregate(root)


def wait_for_main(root, freeze, *, timeout=1800):
    """Use the held coordinator lock to distinguish an active run from an abandoned attempt."""
    import fcntl
    handoff = root/'node_0_verified.json'
    deadline = time.monotonic() + timeout
    seen = False
    with (root/'node_0.lock').open('a') as owner:
        while not handoff.exists():
            try:
                fcntl.flock(owner, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                seen = True
            else:
                fcntl.flock(owner, fcntl.LOCK_UN)
                if handoff.exists():
                    break
                if seen or time.monotonic() >= deadline:
                    raise RuntimeError('Main coordinator exited or failed to start before verified handoff')
            time.sleep(2)
    if read(handoff)['freeze'] != digest(encode(freeze)):
        raise ValueError('Stale node handoff')


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gates', required=True)
    parser.add_argument('--recovery-freeze-sha256')
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--node', type=int, choices=(0, 1), required=True)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--release-sha256', required=True)
    args = parser.parse_args()
    if args.recovery_freeze_sha256 is not None and not re.fullmatch('[a-f0-9]{64}', args.recovery_freeze_sha256):
        parser.error('Invalid recovery freeze digest')
    if (not re.fullmatch(r'[a-zA-Z0-9_-]+', args.run_id)
            or not re.fullmatch(r'exp002-v06-2x4-[a-zA-Z0-9_-]+', args.gates)
            or not re.fullmatch(r'[a-f0-9]{40}|[a-f0-9]{64}', args.commit)
            or not re.fullmatch(r'[a-f0-9]{64}', args.release_sha256)):
        parser.error('Invalid frozen run identity')
    root = WORK / 'runs' / args.run_id
    root.mkdir(parents=True, exist_ok=True)
    window = nullcontext()
    if args.recovery_freeze_sha256:
        from continue_recovery import allocation_timer
        window = allocation_timer()
    with window, (root / f'node_{args.node}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempt = root / 'attempts' / uuid.uuid4().hex
        attempt.mkdir(parents=True)
        publish(attempt / 'start.json', dict(command=sys.argv, time=datetime.now(timezone.utc).isoformat(),
                                             devices=subprocess.check_output(['npu-smi', 'info'], text=True)))
        try:
            freeze, tokenizer = prepare(args, root)
            handoff = root / 'node_0_verified.json'
            if args.node == 1:
                wait_for_main(root, freeze)
            with (root / 'execution.lock').open('a') as execution:
                fcntl.flock(execution, fcntl.LOCK_EX | fcntl.LOCK_NB)
                run(args, root, freeze, tokenizer)
            if args.node == 0:
                publish(handoff, {'freeze': digest(encode(freeze))})
        except BaseException as error:
            publish(attempt / 'failure.json', dict(error=repr(error), time=datetime.now(timezone.utc).isoformat()))
            raise
        publish(attempt / 'measured.json', dict(node=args.node, time=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
