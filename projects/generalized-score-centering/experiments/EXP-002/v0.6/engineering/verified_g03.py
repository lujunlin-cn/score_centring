"""Bind the original g03 gate deployment and g02 evidence before formal validation."""
from datetime import datetime
from pathlib import Path, PurePosixPath

from build_data import digest, encode, sha
from preflight_2x4 import STAGES, local_pairs
from preflight_8card import jobs_for
from run_experiment import verify_gates as _verify_gates
from training import read
from validate_8card_plan import validate_2x4
from verify_inputs import MANIFESTS, MODELS

# Deployment paths are independent of the later formal code package.
G03 = Path('/root/work/hajimi2026/releases/gsc06-g03-61f7c82')
G02 = Path('/root/work/hajimi2026/releases/gsc06-e4bcb3f3')
PIN = '623cc39f4d9604c734567af82529c0eb758481d851561dbb1fab1cc3752809b2'
CANDIDATE = '6bd9d2acfa8612e2847c326ab11405473e885ea26e36716073209ecfd6ec714f'
INHERITANCE = '8510fce00031323da14e984011ec9d164a1a0da2a6812cce2c15fbbb18732589'
# The two already-launched controller instances and their immutable sampling records
# are pinned to logs/g03_confirmation_a.tar.gz. Only the status and recovery job advance.
INSTANCES = ['27cd9fb2141643dab89d31c8be9320d7', 'e6fd1c165c2849e9bd5680fcfec772c4']
SAMPLED = ('7c41709c9fc89d97f61a5d9403201b990226020cb04f32e6216873f9bf045b6c',
           'a22736074b05dbbe2b1732994d52f00a5b9c40aed074d0309b7e715de39b5ea0')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_files(root, files):
    for name, expected in files.items():
        require(sha(root / name) == expected, f'Changed evidence {root / name}')


def release():
    path = G03 / 'gate_freeze_g03.json'
    candidate = G03 / 'candidate.json'
    require(sha(path) == PIN and sha(candidate) == CANDIDATE, 'Changed g03 freeze or candidate')
    freeze = read(path)
    require(read(candidate) == {key: freeze[key] for key in ('commit', 'files', 'sources')}
            and freeze['status'] == 'REVIEWED' and freeze['width'] == 2, 'Unreviewed g03 deployment')
    check_files(G03, freeze['files'])
    present = {p.relative_to(G03).as_posix() for p in (G03/'code').glob('*.py')}
    require(present == {k for k in freeze['files'] if k.endswith('.py')}, 'Unexpected g03 executable files')
    return freeze


def handoff(root, freeze, plan):
    previous = Path(freeze['previous'])
    require(not (previous/'run_manifest.json').exists(), 'g02 already published a terminal gate')
    transfers = previous.parents[1] / 'handoff-g02-g03'
    old_freeze = read(G03 / 'gate_freeze_g02.json')
    require((root/'parity').samefile(previous/'parity'), 'Wrong inherited probability directory')
    for node in range(2):
        require(sha(root/f'node_{node}/inheritance.json') == INHERITANCE, 'Changed inheritance manifest')
    records = read(root / 'node_0/inheritance.json')
    require(len(records) == 2 and records[0]['transfer'] == records[1]['transfer'], 'Handoff set mismatch')
    transfer = records[0]['transfer']
    require(set(transfer) == {p.name for p in transfers.glob('*.json')}, 'Unexpected handoff record')
    check_files(transfers, transfer)
    completion = read(transfers / '0_complete.json')
    require(completion['child']['state'] == 'Z' and completion['child']['exit'] == 0
            and completion['summary'] == sha(previous/'node_0/gradient/pair_0_1/summary.json'),
            'Missing original gradient completion')
    states = []
    for node, record in enumerate(records):
        folder = previous / f'node_{node}'
        check_files(previous, record['files'])
        for stage in ('parity', 'gradient'):
            require((root/f'node_{node}'/stage).samefile(folder/stage), f'Wrong inherited {stage} directory')
        state = read(folder / 'run_manifest.json')
        require(state['status'] == 'BLOCKED' and state.get('error') == 'SystemExit(143)'
                and state['stage'] == 'gradient' and not (folder/'reward').exists()
                and not any((folder/'logs').glob('reward*'))
                and set(state['jobs']) == {'parity', 'gradient'} and state['training_updates'] == 0,
                'Original coordinator did not retire at the gradient barrier')
        identity = digest(encode([previous.name, state['code'], MANIFESTS, plan]))
        require(identity == state['identity'] == record['identity'] == freeze['previous_identity']
                and state['node'] == node and state['model'] == MODELS[node]
                and state['host'] == record['host'] == freeze['hosts'][node]
                and state['instance'] == record['instance'] and state['peer_id'] == records[1-node]['instance']
                and state['plan'] == plan and state['inputs'] == MANIFESTS and record['widths'] == {MODELS[node]: 2},
                'Invalid original node identity')
        env = old_freeze['environment']
        require(state['system'] == env['platform'] and state['python'].split()[0] == env['python']
                and state['command'] == [str(PurePosixPath(old_freeze['commands'][node][1]).parent/'code/preflight_2x4.py'),
                                         '--node', str(node), '--run-id', 'run001-g02'], 'Original launch changed')
        require(all(old_freeze['release']['files'][k] == v for k, v in state['code'].items()), 'Changed g02 release')
        if not states:
            check_files(G02, state['code'])
        else:
            require(state['code'] == states[0]['code'], 'Original releases differ')
        ready, paused, verified, retired = [read(transfers/f'{node}_{event}.json')
                                            for event in ('ready', 'paused', 'verified', 'retired')]
        require(retired['after'] == state and paused['before']['status'] == 'RUNNING'
                and all(e['node'] == node and e['controller'] == ready['controller'] and e['child'] == ready['child']
                        and e['freeze_sha'] == PIN and e['original'] == identity
                        and e['transfer_sha'] == freeze['files']['code/switch_gates.py']
                        for e in (ready, paused, verified, retired))
                and ready['controller']['argv'][2:] == state['command'], 'Changed coordinator at handoff')
        if node == 0:
            require(ready['child']['parent'] == ready['controller']['pid'] and all(
                    ready['child'][key] == completion['child'][key] for key in ('pid', 'start', 'parent')),
                    'Changed gradient child')
        states.append(state)
    return states


def check_job(state, node, old, freeze, plan):
    model = MODELS[node]
    code = {k: v for k, v in freeze['files'].items()
            if k not in ('gate_freeze_g02.json', 'launch_experiment.sh', 'launch_g03.sh')}
    identity = digest(encode([Path(freeze['destination']).name, code, MANIFESTS, plan]))
    expected = dict(node=node, host=freeze['hosts'][node], model=model, run_id=Path(freeze['destination']).name,
                    mode='preflight_only', topology='2x4', training_updates=0, status='NODE_PASSED', stage='recovery',
                    passed=['prepare', 'parity_files', *STAGES], validation_updates_per_arm=1,
                    instance=INSTANCES[node], peer_id=INSTANCES[1-node], identity=identity,
                    code=code, execution_freeze=PIN, commit=freeze['commit'], inputs=MANIFESTS, plan=plan,
                    verified_microbatch={model: 2}, inherited_sha256=INHERITANCE,
                    python=old['python'], system=old['system'],
                    command=[str(PurePosixPath(freeze['commands'][node][1]).parent/'code/resume_gates.py'),
                             str(node), PIN])
    for key, value in expected.items():
        require(state.get(key) == value, f'Node {node} g03 mismatch {key}')
    require('error' not in state and datetime.fromisoformat(old['finished']) <= datetime.fromisoformat(state['started'])
            <= datetime.fromisoformat(state['finished']), 'Invalid g03 completion')
    jobs = {}
    for stage in ('reward', 'recovery'):
        jobs[stage] = list(jobs_for(stage, local_pairs(plan, node), {model: 2}))
        for job in jobs[stage]:
            job['args'][0] = f'overlap_{stage}.py'
    require(state['jobs'] == jobs, 'Changed reward or recovery command')
    return identity


def sampled_evidence(folder, node):
    # Use the archived pre-backward record for each shard's first mixed group.
    # Both its path and its bytes are covered by the immutable snapshot digest.
    records = {}
    for shard, pair in enumerate(('pair_0_1', 'pair_2_3')):
        path = folder / 'reward' / pair
        before, = path.glob('group_??_before_backward.json')
        witness = read(before)['index']
        require(witness in range(16*shard, 16*shard+16), 'Witness belongs to another shard')
        for index in range(16*shard, 16*shard+16):
            final = path / f'group_{index:02d}.json'
            sample = final
            if index == witness:
                sample = before
                done = read(final)
                receipt, = path.glob('witness_*.receipt')
                result = read(receipt.with_suffix('.json'))
                require(result['transfer_sha256'] == receipt.read_text(encoding='ascii').strip()
                        and result['index'] == index and result['model'] == MODELS[node]
                        and result['norms'] == done['gradients'] and result['peak_bytes'] == done['peak_bytes'][1],
                        'Inconsistent learner witness receipt')
                require(done['gradients'] and all(done[k] == v for k, v in read(sample).items() if k != 'gradients'),
                        'Witness differs from original trajectory')
            for file in (sample, path/f'draw_{index:02d}.json'):
                records[file.relative_to(folder).as_posix()] = sha(file)
    require(digest(encode(dict(sorted(records.items())))) == SAMPLED[node], 'Changed g03 sampling records')


def verify_gates(root, tokenizers):
    """Same signature as the frozen verifier. Add evidence for a completed g03 continuation."""
    summary_path = root / 'run_manifest.json'
    if not summary_path.is_file():
        raise RuntimeError('Waiting for the four-stage g03 result')
    summary = read(summary_path)
    if (summary.get('status') != 'GATES_PASSED' or summary.get('passed') != list(STAGES)
            or summary.get('stage') != 'summary' or summary.get('training_updates') != 0):
        raise RuntimeError('Missing four-stage g03 completion')
    freeze = release()
    require(root == Path(freeze['destination']) and summary['run_id'] == root.name
            and summary['execution_freeze'] == PIN and summary['inherited_sha256'] == INHERITANCE
            and summary['topology'] == '2x4' and summary['instances'] == INSTANCES
            and summary['nodes'] == ['node_0/run_manifest.json', 'node_1/run_manifest.json'], 'Wrong global g03 identity')
    plan = validate_2x4(G03 / 'device_plan_2x4.json')
    previous = handoff(root, freeze, plan)
    node_hashes = []
    for node, old in enumerate(previous):
        folder = root / f'node_{node}'
        state = read(folder / 'run_manifest.json')
        require(not (folder/'confirmation_error.json').exists(), 'Failed peer confirmation')
        require(check_job(state, node, old, freeze, plan) == summary['identity'], 'Changed g03 identity')
        sampled_evidence(folder, node)
        env = read(folder/'parity/pair_0_1/environment.json')
        expected = freeze['environment']
        require(env['python'].split()[0] == expected['python'] and env['os'] == expected['platform'] and all(
                env['versions'][k] == expected[k.replace('-', '_')] for k in ('torch', 'torch-npu', 'transformers', 'numpy')),
                'Gate package versions differ')
        node_hashes.append(sha(folder/'run_manifest.json'))
    result = _verify_gates(root, tokenizers)
    require(result['identity'] == summary['identity'] and result['hosts'] == freeze['hosts']
            and result['widths'] == {name: 2 for name in MODELS}, 'Incompatible gate result')
    result['provenance'] = dict(commit=freeze['commit'], gate_freeze_sha256=PIN, candidate_sha256=CANDIDATE,
                                previous_identity=freeze['previous_identity'], inheritance_sha256=INHERITANCE,
                                nodes=node_hashes, instances=INSTANCES, sampled_sha256=list(SAMPLED),
                                commands=[cmd[:-1]+[PIN] for cmd in freeze['commands']],
                                stages=list(STAGES), verified=True)
    return result
