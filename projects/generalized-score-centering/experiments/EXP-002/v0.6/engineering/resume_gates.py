"""Resume EXP-002 v0.6 at the reward barrier with immutable g02 gradient evidence."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
import sys
import threading
import uuid

from build_data import digest, encode, record, sha
from preflight_2x4 import Rendezvous, STAGES, chain, collect, local_pairs, validate_2x4
from run_experiment import GATED_FILES, check_short
from switch_gates import IDENTITY, INSTANCES, OLD, RECORDS, SOURCE, node_state
from training import publish, read
from verify_inputs import MANIFESTS, MODELS, verify_matrix

ROOT = Path(__file__).resolve().parents[1]
DEST = SOURCE.with_name('exp002-v06-2x4-run001-g03')


def verify_release(pin):
    path = ROOT/'gate_freeze_g03.json'
    if sha(path) != pin:
        raise ValueError('Unexpected g03 execution freeze')
    freeze = read(path)
    if (freeze['previous_identity'] != IDENTITY or freeze['destination'] != str(DEST)
            or freeze['protocol'] != sha(ROOT/'spec_v0_6.md') or freeze['width'] != 2
            or not freeze['commit'].strip('0') or freeze['status'] != 'REVIEWED'):
        raise ValueError('Unexpected g03 release')
    required = {'code/'+name for name in (*GATED_FILES,'switch_gates.py','resume_gates.py',
                    'overlap_reward.py','overlap_recovery.py','parallel_sampling.py','graph_sampling.py',
                    'kv_replay.py','run_experiment.py','training.py')}
    if not required <= set(freeze['files']):
        raise ValueError('Incomplete deployment')
    for file, checksum in freeze['files'].items():
        if sha(ROOT/file) != checksum:
            raise ValueError(f'Changed deployed file {file}')
    if {str(f.relative_to(ROOT)) for f in (ROOT/'code').glob('*.py')} != {
            k for k in freeze['files'] if k.startswith('code/') and k.endswith('.py')}:
        raise ValueError('Untracked source on deployed path')
    return freeze


def verify_previous(node, pin, plan):
    """Re-read all old source files and both halves of the gate at each launch."""
    previous = node_state(node)
    transition = read(RECORDS/f'{node}_retired.json')
    paused = read(RECORDS/f'{node}_paused.json')
    if (previous['status'] != 'BLOCKED' or previous.get('error') != 'SystemExit(143)'
            or previous != transition['after'] or previous['plan'] != plan or previous['inputs'] != MANIFESTS
            or previous['node'] != node or previous['instance'] != INSTANCES[node]
            or previous['identity'] != digest(encode([SOURCE.name,previous['code'],MANIFESTS,plan]))
            or previous['training_updates'] != 0 or previous['model'] != MODELS[node]
            or previous['passed'] != ['prepare','parity_files','parity'] + (['gradient'] if node == 1 else [])):
        raise RuntimeError('g02 handoff identity or stage mismatch')
    for key, value in paused['before'].items():
        if key != 'status' and previous.get(key) != value:
            raise RuntimeError(f'Original manifest changed {key}')
    for file, expected in previous['code'].items():
        if sha(OLD.parent/file) != expected:
            raise ValueError(f'Changed g02 file {file}')
    for file in [*('code/'+k for k in GATED_FILES), 'spec_v0_6.md','protocol_freeze.md',
                 'launch_2x4_preflight.sh','device_plan_2x4.json']:
        if sha(ROOT/file) != previous['code'][file]:
            raise RuntimeError(f'Inherited gate code mismatch {file}')
    if node == 1 and previous.get('verified_microbatch') != {MODELS[1]:2}:
        raise ValueError('Invalid original Worker verification')
    ready = read(RECORDS/f'{node}_ready.json')
    verified = read(RECORDS/f'{node}_verified.json')
    completed = read(RECORDS/'0_complete.json')
    for state in (paused,verified,transition):
        if (state['controller'] != ready['controller'] or state['child'] != ready['child']
                or state['node'] != node or state['controller']['argv'][2:] != previous['command']):
            raise RuntimeError('Changed process at transition')
    if node == 0 and (not ready['child'] or ready['controller']['pid'] != ready['child']['parent']
                      or any(ready['child'][k] != completed['child'][k] for k in ('pid','start','parent'))):
        raise RuntimeError('Changed gradient child')
    for entry in (ready,paused,verified,transition,completed):
        if (entry['freeze_sha'] != pin or entry['original'] != IDENTITY
                or entry['transfer_sha'] != sha(ROOT/'code/switch_gates.py')):
            raise RuntimeError('Changed handoff release')
    original = SOURCE/f'node_{node}'
    if (completed['child']['exit'] != 0 or completed['child']['state'] != 'Z'
            or completed['summary'] != sha(SOURCE/'node_0/gradient/pair_0_1/summary.json')):
        raise RuntimeError('Missing gradient child success')
    pairs = local_pairs(plan,node)
    jobs = list(chain.jobs_for('gradient',pairs,parity_dir=str(SOURCE/'parity/merged')))
    if previous['jobs']['gradient'] != jobs:
        raise ValueError('Changed gradient command')
    merged = SOURCE/'parity/merged'
    matrix = verify_matrix(merged,original/'data')
    widths = chain.verify_gradients(original,jobs,matrix)
    name = MODELS[node]
    if widths != {name:2}:
        raise ValueError('Unsupported measured width')
    gradient = original/jobs[0]['folder']
    check_short(SOURCE,gradient,name,node)
    summary = read(gradient/'summary.json')['models'][name]
    if [e['batch'] for e in summary['oom']] != [8,4] or any('out of memory' not in e['error'].lower() for e in summary['oom']):
        raise ValueError('Different fallback order')
    for arm in chain.arms(name):
        raw = read(gradient / f'{name}_2_{arm}_long.json')
        norms = [row[0] for row in raw['data'].values()]
        if (raw['tensors'] != 310 or raw['elements'] != (596049920,1720574976)[node]
                or not all(0 <= x < math.inf for x in norms)
                or not math.isclose(math.hypot(*norms),raw['norm'],rel_tol=1e-12)):
            raise RuntimeError('Invalid full gradient evidence')
    files = [original/'run_manifest.json', *original.glob('logs/*.log')]
    for folder in (gradient, original/'parity', merged):
        files.extend(f for f in folder.rglob('*') if f.is_file())
    return dict(source=SOURCE.name,identity=IDENTITY,host=previous['host'],instance=previous['instance'],
                widths=widths,files={str(f.relative_to(SOURCE)):sha(f) for f in sorted(files)},
                transfer={file.name:sha(file) for file in sorted(RECORDS.glob('*.json'))})


def execute(link, plan, pin):
    node, out, manifest = link.node, link.out, link.manifest
    name = MODELS[node]
    peer = link.wait(lambda other: True)
    manifest['peer_id'] = peer['instance']
    chain.save_manifest(out, manifest)
    link.wait(lambda other: other.get('peer_id') == manifest['instance'])
    chain.prepare(out,models=(name,),cards=4)
    sources = [verify_previous(i,pin,plan) for i in range(2)]
    if sources[node]['host'] != socket.gethostname():
        raise RuntimeError('Different host')
    publish(out/'inheritance.json',sources)
    manifest['inherited_sha256'] = sha(out/'inheritance.json')
    link.exchange('prepare')
    if sha(link.peer/'inheritance.json') != manifest['inherited_sha256']:
        raise RuntimeError('Hosts disagree about inherited evidence')
    for folder in ('parity','gradient'):
        (out/folder).symlink_to(SOURCE/f'node_{node}'/folder,target_is_directory=True)
    if node == 0:
        (link.root/'parity').symlink_to(SOURCE/'parity',target_is_directory=True)
    widths = sources[node]['widths']
    manifest['verified_microbatch'] = widths
    for stage in ('parity_files','parity','gradient'):
        link.exchange(stage)
    pairs = local_pairs(plan,node)
    for stage in ('reward','recovery'):
        jobs = list(chain.jobs_for(stage,pairs,widths))
        for job in jobs:
            job['args'][0] = 'overlap_reward.py' if stage == 'reward' else 'overlap_recovery.py'
        manifest['stage'] = stage
        manifest['jobs'][stage] = jobs
        chain.save_manifest(out, manifest)
        (out/stage).mkdir()
        link.poll()
        chain.run_parallel(out,stage,jobs,check_peer=link.poll)
        if stage == 'reward':
            chain.verify_rewards(out,jobs,models=(name,))
        else:
            chain.verify_recovery(out,jobs)
            manifest['validation_updates_per_arm'] = 1
        link.exchange(stage)
    if node == 0:
        record(link.root/'reward_summary.json',collect(link.root,'reward/summary.json'))
        record(link.root/'checkpoint_manifest.json',collect(link.root,'checkpoint_manifest.json'))


def run(node,pin):
    freeze = verify_release(pin)
    if freeze['hosts'][node] != socket.gethostname():
        raise ValueError('Unexpected host')
    plan = validate_2x4(ROOT/'device_plan_2x4.json')
    manifest = chain.make_manifest(plan,'2x4')
    manifest.update(node=node,host=socket.gethostname(),run_id=DEST.name,instance=uuid.uuid4().hex,
                    model=MODELS[node],peer_timeout_s=600,execution_freeze=pin,commit=freeze['commit'])
    manifest['identity'] = digest(encode([DEST.name,manifest['code'],MANIFESTS,plan]))
    link = Rendezvous(DEST,node,manifest,600)
    link.out.mkdir(parents=True,exist_ok=False)
    (link.out/'logs').mkdir()
    chain.save_manifest(link.out,manifest)
    pulse = threading.Thread(target=link.heartbeat,daemon=True)
    pulse.start()
    try:
        execute(link,plan,pin)
        manifest.update(status='NODE_PASSED',finished=chain.now())
        chain.save_manifest(link.out,manifest)
        if node == 0:
            link.wait(lambda other:other['status']=='NODE_PASSED')
            chain.save_manifest(DEST,dict(status='GATES_PASSED',topology='2x4',training_updates=0,
                run_id=DEST.name,identity=manifest['identity'],stage='summary',execution_freeze=pin,
                inherited_sha256=manifest['inherited_sha256'],instances=[manifest['instance'],manifest['peer_id']],
                passed=STAGES,nodes=['node_0/run_manifest.json','node_1/run_manifest.json'],finished=chain.now()))
    except BaseException as exc:
        manifest.update(status='BLOCKED',error=repr(exc),finished=chain.now())
        chain.save_manifest(link.out,manifest)
        raise
    else:
        if node == 1:
            link.confirm()
    finally:
        link.stop.set()
        pulse.join()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('node',type=int,choices=(0,1))
    parser.add_argument('freeze_sha')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM,chain.interrupt)
    run(args.node,args.freeze_sha)
