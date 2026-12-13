"""Safely retire only the original gate coordinators after the last gradient child exits.

Start on host 0 and host 1 before the last gradient result. Both principals agree
on a specific approved release. Only the preflight controller is paused. The
original child finishes normally and remains available for exit-code checks.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import re
from pathlib import Path
import signal
import socket
import time

BASE = Path('/root/work/hajimi2026/releases')
STORAGE = Path('/root/work/filestorage/ckpt/exp002-v06')
SOURCE = STORAGE / 'workspaces/exp002-v06-2x4-run001-g02'
RECORDS = STORAGE / 'handoff-g02-g03'
IDENTITY = '4a89bdb115f553a30dd3faebe365dd69f2f3555e3495cf2ae1a5efc1c28215c0'
INSTANCES = ('52fc1581042b4a9b9563a38ec2a7af52', '7132c4a57ec64e52b92e52f8c2efd481')
OLD = BASE / 'gsc06-e4bcb3f3/code'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def node_state(i):
    folder = SOURCE / f'node_{i}'
    state = read(folder / 'run_manifest.json')
    if (state['run_id'] != SOURCE.name or state['identity'] != IDENTITY or state['instance'] != INSTANCES[i]
            or state['peer_id'] != INSTANCES[1-i] or state['stage'] != 'gradient'
            or 'reward' in state['jobs'] or (folder/'reward').exists()
            or any((folder/'logs').glob('reward*')) or (SOURCE/'run_manifest.json').exists()):
        raise RuntimeError('Existing confirmation or different gate identity')
    return state


def process(pid):
    fields = ['pid','comm',*Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()]
    return dict(pid=pid, state=fields[2], parent=int(fields[3]), start=int(fields[21]), exit=int(fields[51]))


def locate(argv):
    candidates = []
    for folder in Path('/proc').glob('[0-9]*'):
        try:
            cmd = (folder/'cmdline').read_bytes().decode(errors='replace').rstrip('\0').split('\0')
            if cmd[2:] == argv and cmd[1] == '-Bu' and re.fullmatch(r'python3(?:\.\d+)?', Path(cmd[0]).name):
                candidates.append(dict(process(int(folder.name)), argv=cmd))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    entry, = candidates
    return entry


def send(target, action):
    # Kernel 4.19 lacks pidfd_open. Match the process start tick and original argv.
    current = process(target['pid'])
    cmdline = Path(f"/proc/{target['pid']}/cmdline").read_bytes().decode().rstrip('\0').split('\0')
    if current['start'] != target['start'] or cmdline != target['argv'] or cmdline[2] != str(OLD/'preflight_2x4.py'):
        raise ValueError('Changed process identity')
    os.kill(target['pid'], action)


def wait_until(predicate, seconds, delay=.2):
    limit = time.monotonic()+seconds
    while not predicate():
        if time.monotonic() > limit:
            raise TimeoutError('Handoff condition timed out')
        time.sleep(delay)


def record(node, event, **details):
    dest = RECORDS/f'{node}_{event}.json'
    temp = dest.with_suffix('.pending')
    value = dict(node=node, event=event, time=datetime.now(timezone.utc).isoformat(), **details)
    with temp.open('x') as handle:
        json.dump(value,handle,indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    if dest.exists():
        raise FileExistsError(dest)
    temp.rename(dest)
    print(event, node, value['time'], flush=True)


def inspect(node):
    state = node_state(node)
    if socket.gethostname() != state['host'] or state['status'] != 'RUNNING':
        raise ValueError('Invalid old coordinator host or status')
    controller = locate([str(OLD/'preflight_2x4.py'),'--node',str(node),'--run-id','run001-g02'])
    child = None
    if node == 0:
        child = locate([str(OLD/'gradient_gate.py'),str(SOURCE/'parity/merged'),'gradient/pair_0_1',
                        '--model','Qwen3-0.6B'])
        if child['parent'] != controller['pid'] or 'gradient' in state['passed']:
            raise RuntimeError('Expected active 0.6B gradient subprocess')
    elif 'gradient' not in state['passed']:
        raise RuntimeError('Worker has no completed gradient')
    if controller['state'] not in ('R','S','D'):
        raise RuntimeError('Coordinator not running')
    return controller,child


def stopped(target):
    try:
        state = process(target['pid'])
    except FileNotFoundError:
        return True
    return state['start'] == target['start'] and state['state'] == 'Z' and state['exit'] == 143 << 8


def check_barrier(node, controller, child):
    state = node_state(node)
    if (state['status'] != 'RUNNING'
            or state['passed'] != ['prepare','parity_files','parity'] + (['gradient'] if node else [])):
        raise RuntimeError('No longer at the g02 gradient barrier')
    if node == 0:
        actual = process(child['pid'])
        if actual['parent'] != controller['pid'] or actual['start'] != child['start']:
            raise RuntimeError('Gradient subprocess identity changed')
    return state


def transfer(node, freeze, pin):
    from resume_gates import verify_release
    if freeze.resolve() != Path(__file__).resolve().parents[1]/'gate_freeze_g03.json':
        raise ValueError('Unexpected release directory')
    verify_release(pin)
    controller, child = inspect(node)
    RECORDS.mkdir(exist_ok=True)
    identity = dict(transfer_sha=sha(Path(__file__)), freeze_sha=sha(freeze), original=IDENTITY)
    record(node,'ready',controller=controller,child=child,**identity)
    peer = RECORDS / f'{1-node}_ready.json'
    wait_until(peer.exists,180)
    if any(read(peer)[k] != v for k,v in identity.items()):
        raise ValueError('Unmatched cutover releases')
    if node == 1:
        wait_until((RECORDS/'0_paused.json').exists,90)
    saved = check_barrier(node,controller,child)
    send(controller,signal.SIGSTOP)
    try:
        wait_until(lambda: process(controller['pid'])['state']=='T',5)
        check = check_barrier(node,controller,child)
        if check != saved or check['status']!='RUNNING':
            raise RuntimeError('Coordinator crossed barrier')
        record(node,'paused',before=check,controller=controller,child=child,**identity)
        wait_until((RECORDS/f'{1-node}_paused.json').exists,60)
        if node == 0:
            def completed():
                candidate = process(child['pid'])
                if candidate['start'] != child['start'] or candidate['parent'] != controller['pid']:
                    raise ValueError('Gradient task changed')
                return candidate['state']=='Z'
            wait_until(completed, 10800,delay=2)
            result = process(child['pid'])
            if result['exit'] != 0:
                raise RuntimeError('Gradient subprocess failed')
            summary = SOURCE/'node_0/gradient/pair_0_1/summary.json'
            record(node,'complete',child=result,summary=sha(summary),**identity)
        else:
            wait_until((RECORDS/'0_complete.json').exists,10900,delay=2)
        for i in (0,1):
            node_state(i)
        record(node,'verified',controller=controller,child=child,**identity)
        wait_until((RECORDS/f'{1-node}_verified.json').exists,90)
        send(controller,signal.SIGTERM)
        send(controller,signal.SIGCONT)
        wait_until(lambda: stopped(controller),90)
        current=node_state(node)
        if current['status']!='BLOCKED' or current.get('error')!='SystemExit(143)':
            raise ValueError('Unexpected termination cause')
        record(node,'retired',after=current,controller=controller,child=child,**identity)
        wait_until((RECORDS/f'{1-node}_retired.json').exists,120)
    except BaseException as error:
        record(node,'error',cause=repr(error),**identity)
        raise


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('node',type=int,choices=(0,1))
    parser.add_argument('--freeze',type=Path)
    parser.add_argument('--pin')
    args=parser.parse_args()
    if args.freeze is None:
        print(inspect(args.node))
    else:
        transfer(args.node,args.freeze,args.pin)
