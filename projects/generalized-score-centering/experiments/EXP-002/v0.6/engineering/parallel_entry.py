"""Two-host coordinator for the audited EXP-002 v0.6 stage order."""
import argparse
from contextlib import contextmanager
import os
import re
import signal
import socket
import subprocess
import sys
import uuid

from continue_recovery import allocation_timer, check_time
from parallel_cases import run
from preflight_8card import interrupt, now
from run_experiment import WORK, prepare
from training import publish


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--gates', required=True)
    parser.add_argument('--recovery-freeze-sha256')
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--node', type=int, choices=(0, 1), required=True)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--release-sha256', required=True)
    args = parser.parse_args(argv)
    if (not re.fullmatch(r'[a-zA-Z0-9_-]+', args.run_id)
            or not re.fullmatch(r'exp002-v06-2x4-[a-zA-Z0-9_-]+', args.gates)
            or not re.fullmatch(r'[a-f0-9]{40}|[a-f0-9]{64}', args.commit)
            or not re.fullmatch(r'[a-f0-9]{64}', args.release_sha256)
            or (args.recovery_freeze_sha256 is not None
                and not re.fullmatch(r'[a-f0-9]{64}', args.recovery_freeze_sha256))):
        parser.error('Invalid frozen run identity')
    return args


@contextmanager
def coordinator_lock(root, node):
    """Own one experiment on this host, including restarts under a new run ID."""
    import fcntl
    with (WORK / f'formal_node_{node}.lock').open('a') as host, (root / f'node_{node}.lock').open('a') as local:
        for handle in (host, local):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def coordinate(args, root, attempt):
    publish(attempt / 'start.json', dict(command=sys.argv, time=now(), pid=os.getpid(), node=args.node,
            host=socket.gethostname(), devices=subprocess.check_output(['npu-smi', 'info'], text=True, timeout=20)))
    try:
        freeze, _ = prepare(args, root, parallel=True)
        if freeze['commands'][args.node][1:] != sys.argv[1:]:
            raise ValueError('Command differs from the paired execution freeze')
        check_time()
        run(args, root, freeze, attempt)
        check_time()
    except BaseException as error:
        publish(attempt / 'failure.json', dict(error=repr(error), node=args.node, time=now()))
        raise
    publish(attempt / 'measured.json', dict(node=args.node, time=now()))


def main():
    args = arguments(sys.argv[1:])
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    root = WORK / 'runs' / args.run_id
    with allocation_timer():
        root.mkdir(parents=True, exist_ok=True)
        with coordinator_lock(root, args.node):
            attempt = root / 'attempts' / uuid.uuid4().hex
            attempt.mkdir(parents=True)
            coordinate(args, root, attempt)


if __name__ == '__main__':
    main()
