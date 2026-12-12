"""Two four-NPU containers, one model per container, with shared-directory barriers."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import socket
import threading
import time
import uuid

from build_data import digest, encode, record
import preflight_8card as chain
from validate_8card_plan import validate_2x4
from verify_inputs import MODELS, verify_matrix

STAGES = ('parity', 'gradient', 'reward', 'recovery')


def local_pairs(plan, node):
    name = plan['nodes'][node]['model']
    return [dict(pair, model=name) for pair in plan['local_pairs']]


class Rendezvous:
    """Exchange atomic node manifests and detect lost peers without synchronizing clocks."""
    def __init__(self, root, node, manifest, timeout):
        self.root = root
        self.node = node
        self.out = root / f'node_{node}'
        self.peer = root / f'node_{1-node}'
        self.manifest = manifest
        self.timeout = timeout
        self.delay = min(2., timeout / 10)
        self.last_seen = time.monotonic()
        self.last_beat = None
        self.next_poll = 0.
        self.stop = threading.Event()

    def heartbeat(self):
        beat = self.out / 'heartbeat'
        while not self.stop.is_set():
            beat.touch()
            self.stop.wait(min(10., self.timeout / 5))

    def read_peer(self):
        try:
            other = json.loads(chain.manifest_io((self.peer / 'run_manifest.json').read_text, encoding='utf-8'))
        except FileNotFoundError:
            other = None
        if other is not None:
            if other['node'] != 1-self.node or other['identity'] != self.manifest['identity']:
                raise ValueError('Peer has a different node, run ID, code, plan or data manifest')
            if other['status'] == 'BLOCKED':
                raise RuntimeError(f"Peer blocked at {other['stage']}: {other.get('error')}")
            if other.get('peer_id', self.manifest['instance']) != self.manifest['instance']:
                raise ValueError('Peer belongs to an earlier attempt')
            if self.manifest.get('peer_id', other['instance']) != other['instance']:
                raise ValueError('Peer changed during preflight')
            try:
                beat = (self.peer / 'heartbeat').stat().st_mtime_ns
            except FileNotFoundError:
                beat = None
            if beat is not None and beat != self.last_beat:
                self.last_seen = time.monotonic()
                self.last_beat = beat
        if time.monotonic() - self.last_seen > self.timeout:
            raise TimeoutError(f'No live peer in {self.peer}. Check both submissions and shared storage.')
        return other

    def poll(self):
        if time.monotonic() >= self.next_poll:
            self.read_peer()
            self.next_poll = time.monotonic() + self.delay

    def wait(self, condition):
        while True:
            other = self.read_peer()
            if other is not None and condition(other):
                return other
            time.sleep(self.delay)

    def exchange(self, stage):
        self.manifest['passed'].append(stage)
        chain.save_manifest(self.out, self.manifest)
        self.wait(lambda peer: stage in peer['passed'])

    def confirm(self):
        # A delayed read must never change an already committed node result.
        try:
            while True:
                try:
                    summary = json.loads(chain.manifest_io((self.root / 'run_manifest.json').read_text, encoding='utf-8'))
                except FileNotFoundError:
                    self.read_peer()
                    time.sleep(self.delay)
                    continue
                if (summary['status'] != 'GATES_PASSED' or summary['identity'] != self.manifest['identity']
                        or summary['run_id'] != self.manifest['run_id']
                        or summary['instances'] != [self.manifest['peer_id'], self.manifest['instance']]):
                    raise ValueError('Global preflight result belongs to a different attempt')
                return
        except BaseException as error:
            record(self.out / 'confirmation_error.json', dict(error=repr(error), time=chain.now()))
            raise


def collect(root, filename):
    result = {}
    for node, name in enumerate(MODELS):
        summary = json.loads((root / f'node_{node}' / filename).read_text(encoding='utf-8'))
        if set(summary) != {name}:
            raise ValueError(f'Unexpected model in node_{node}/{filename}')
        result.update(summary)
    return result


def execute(link, plan):
    root, out, manifest = link.root, link.out, link.manifest
    model = manifest['model']
    pairs = local_pairs(plan, link.node)
    peer = link.wait(lambda other: True)
    manifest['peer_id'] = peer['instance']
    chain.save_manifest(out, manifest)
    link.wait(lambda other: other.get('peer_id') == manifest['instance'])
    chain.prepare(out, models=(model,), cards=4)
    link.exchange('prepare')
    merged = root / 'parity' / 'merged'
    widths = None
    for stage in STAGES:
        jobs = list(chain.jobs_for(stage, pairs, widths, parity_dir=str(merged)))
        manifest['stage'] = stage
        manifest['jobs'][stage] = jobs
        chain.save_manifest(out, manifest)
        (out / stage).mkdir()
        link.poll()
        chain.run_parallel(out, stage, jobs, check_peer=link.poll)
        if stage == 'parity':
            link.exchange('parity_files')
            if link.node == 0:
                inputs = [root / f'node_{i}' / job['folder'] for i in (0, 1)
                          for job in chain.jobs_for('parity', local_pairs(plan, i))]
                merged.parent.mkdir()
                chain.merge(inputs, merged)
            else:
                link.wait(lambda other: 'parity' in other['passed'])
            matrix = verify_matrix(merged, out / 'data')
        elif stage == 'gradient':
            widths = chain.verify_gradients(out, jobs, matrix)
            manifest['verified_microbatch'] = widths
        elif stage == 'reward':
            chain.verify_rewards(out, jobs, models=(model,))
        else:
            chain.verify_recovery(out, jobs)
            manifest['validation_updates_per_arm'] = 1
        link.exchange(stage)
    if link.node == 0:
        record(root / 'reward_summary.json', collect(root, 'reward/summary.json'))
        record(root / 'checkpoint_manifest.json', collect(root, 'checkpoint_manifest.json'))


def run(root, node, plan, timeout=600):
    root = root.resolve()
    manifest = chain.make_manifest(plan, '2x4')
    manifest.update(node=node, host=socket.gethostname(), run_id=root.name, instance=uuid.uuid4().hex,
                    model=plan['nodes'][node]['model'], peer_timeout_s=timeout)
    manifest['identity'] = digest(encode([root.name, manifest['code'], manifest['inputs'], plan]))
    link = Rendezvous(root, node, manifest, timeout)
    # Exclusive per-node creation permits either launch order and rejects duplicate submissions.
    link.out.mkdir(parents=True, exist_ok=False)
    (link.out / 'logs').mkdir()
    chain.save_manifest(link.out, manifest)
    pulse = threading.Thread(target=link.heartbeat, daemon=True)
    pulse.start()
    try:
        execute(link, plan)
        manifest.update(status='NODE_PASSED', finished=chain.now())
        chain.save_manifest(link.out, manifest)
        if node == 0:
            link.wait(lambda other: other['status'] == 'NODE_PASSED')
            chain.save_manifest(root, dict(status='GATES_PASSED', topology='2x4', training_updates=0,
                                run_id=manifest['run_id'], identity=manifest['identity'], stage='summary',
                                instances=[manifest['instance'], manifest['peer_id']],
                                passed=STAGES, nodes=['node_0/run_manifest.json', 'node_1/run_manifest.json'],
                                finished=chain.now()))
    except BaseException as exc:
        manifest.update(status='BLOCKED', error=repr(exc), finished=chain.now())
        chain.save_manifest(link.out, manifest)
        raise
    else:
        if node == 1:
            link.confirm()
    finally:
        link.stop.set()
        pulse.join()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--node', type=int, choices=(0, 1))
    parser.add_argument('--run-id', help='Fresh ID shared by both containers')
    parser.add_argument('--shared-root', type=Path,
                        default=Path(os.getenv('HX_EXP_ROOT', chain.DEFAULT_ROOT)) / 'workspaces')
    parser.add_argument('--peer-timeout', type=int, default=600, help='Seconds without peer heartbeat')
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    plan = validate_2x4(chain.ROOT / 'device_plan_2x4.json')
    if args.plan:
        nodes = (0, 1) if args.node is None else (args.node,)
        print(json.dumps({f'node_{i}': local_pairs(plan, i) for i in nodes}, indent=2))
    else:
        if args.node is None or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}', args.run_id or ''):
            parser.error('Specify --node 0 or 1 and the same alphanumeric --run-id on both nodes')
        if args.peer_timeout <= 0:
            parser.error('--peer-timeout must be positive')
        signal.signal(signal.SIGTERM, chain.interrupt)
        run(args.shared_root / f'exp002-v03-2x4-{args.run_id}', args.node, plan, args.peer_timeout)
