"""Control a single-node training task, with immutable release and persisted run state."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
import uuid

from runtime11 import SEEDS, MODEL, digest, dual, pair_for, publish, read

RELEASE = Path(__file__).resolve().parents[1]
STORE = Path('/root/work/filestorage')
CORPUS = STORE/'datasets/exp002-countdown-v0.6'
FORMAL = STORE/'ckpt/exp002-v11/RUN-001'
EXPANDED = FORMAL.with_name('RUN-002')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify_release(folder):
    manifest = read(folder/'release.json')
    if manifest['protocol'] != 'EXP-002/v1.1':
        raise ValueError('Wrong release version')
    for path, expected in manifest['files'].items():
        if sha(folder/path) != expected:
            raise ValueError(f'Changed source {path}')
    actual = {str(p.relative_to(folder)) for p in (folder/'code').rglob('*.py')}
    if actual != {p for p in manifest['files'] if p.startswith('code/') and p.endswith('.py')}:
        raise ValueError('Untracked worker module')
    return manifest


def physical_devices(info, expected_count):
    # npu-smi reports host IDs. ASCEND_RT_VISIBLE_DEVICES indexes the container.
    info = re.split(r'(?m)^\s*\|\s*NPU\s+Chip\s*\|\s*Process\s+id\b', info, maxsplit=1)[0]
    rows = re.findall(r'^\s*\|\s*(\d+)\s+([^\s|]+)\s*\|\s*([^\s|]+)', info, re.MULTILINE)
    devices = [int(device) for device, _, _ in rows]
    if (len(rows) != expected_count or len(set(devices)) != expected_count
            or any(model != '910B2' or health != 'OK' for _, model, health in rows)):
        raise ValueError(f'Expected {expected_count} distinct healthy 910B2 cards, found {rows}')
    return [str(device) for device in devices]


def verify_inputs(folder):
    proof = read(folder/'input_check.json')
    for name, prefix in [('model_check','model'),('dataset_check','root')]:
        item = proof[name]
        for filename, expected in item['hashes'].items():
            if sha(Path(item[prefix])/filename) != expected:
                raise ValueError(f'Input mismatch {filename}')
    versions = {name:importlib.metadata.version(name) for name in proof['model_check']['packages']}
    if versions != proof['model_check']['packages'] or platform.python_version() != proof['model_check']['python']:
        raise ValueError(f'Unexpected image {versions}, {platform.python_version()}')
    info = subprocess.check_output(['npu-smi','info'], text=True, timeout=25)
    units = physical_devices(info, 6 if dual() else 4)
    print('PHYSICAL_910B2', units, 'LOGICAL_PAIRS', [pair_for(i) for i in range(3)], flush=True)
    mounts = {str(root): subprocess.check_output(['findmnt', '-T', str(root), '-n', '-o', 'TARGET,FSTYPE'],
                                                text=True).strip() for root in (folder, STORE)}
    for target, path in [(folder, '/root/work'), (STORE, str(STORE))]:
        fields = mounts[str(target)].split()
        if len(fields) != 2 or fields[0] != path or fields[1] not in ('nfs', 'nfs4'):
            raise ValueError(f'Missing NFS mount {path}')
    if not os.path.ismount(STORE) or not os.access(STORE/'ckpt', os.W_OK):
        raise RuntimeError('Missing persistent checkpoint mount')
    import tempfile
    with tempfile.TemporaryFile(dir=STORE/'ckpt') as probe:
        probe.write(b'gsc11')
        probe.flush()
        os.fsync(probe.fileno())
        probe.seek(0)
        if probe.read() != b'gsc11':
            raise OSError('Persistent volume readback failed')
    return dict(mounts=mounts, python=platform.python_version(), packages=versions, machine=platform.machine(),
                host=socket.gethostname(), os=platform.platform(), devices=units, smi=info,
                free_bytes=shutil.disk_usage(STORE).free)


def freeze_config(folder, checksum):
    release = verify_release(folder)
    path = folder/'execution_freeze.json'
    if not checksum or sha(path) != checksum:
        raise ValueError('Unexpected execution freeze')
    config = read(path)
    if (config['commit'] != release['commit'] or config['protocol'] != release['protocol']
            or config['release_sha256'] != sha(folder/'release.json') or config['run'] != str(FORMAL)
            or config['tier'] not in ('large','standard') or config['seeds'] != list(SEEDS)
            or config['model'] != MODEL or config['review'] != 'PASS'
            or not 0 < config['runtime_seconds'] <= 108000):
        raise ValueError('Unapproved execution configuration')
    return config


def stop_processes(workers):
    for worker in workers:
        if worker.poll() is None:
            worker.terminate()
    for worker in workers:
        try:
            worker.wait(timeout=10)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()


def run_phase(phase, attempt, root, deadline, *, engineering=None):
    print('PHASE_START', phase, attempt, time.time(), flush=True)
    workers = []
    sample_at = 0
    try:
        for slot in range(3):
            pair = pair_for(slot)
            env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=pair, EXP002_PAIR=pair,
                       GSC_DEADLINE=str(deadline), GSC_ATTEMPT=str(attempt), GSC_CONTROLLER=str(os.getpid()))
            command = [sys.executable,'-Bu',str(Path(__file__).resolve()),'--child',phase,
                       '--slot',str(slot),'--root',str(root),'--attempt',str(attempt)]
            if engineering is not None:
                env['GSC_ENGINEERING'] = json.dumps(engineering)
            # Inherit an already locked open file description. A direct child invocation
            # cannot join a live run, even with copies of earlier receipts.
            inherited = ()
            if 'GSC_LOCK' in os.environ:
                inherited = (int(os.environ['GSC_LOCK']),)
            with (attempt/f'{phase}_{slot}.log').open('xb') as log:
                workers.append(subprocess.Popen(command, env=env, cwd=CORPUS, stdout=log, stderr=log,
                                                pass_fds=inherited))
        while True:
            if time.time() >= deadline:
                raise TimeoutError('Budget reached')
            codes = [proc.poll() for proc in workers]
            if any(code not in (0,None) for code in codes):
                errors = [read(path) for path in attempt.glob(f'{phase}_*.error.json')]
                if any(e.get('budget') for e in errors):
                    raise TimeoutError('Worker deadline')
                if errors and not all(e.get('transient') for e in errors):
                    raise ValueError(f'{phase} failed {codes}')
                raise InterruptedError(f'{phase} worker lost {codes}')
            if all(code == 0 for code in codes):
                return
            if time.monotonic() >= sample_at:
                status = subprocess.run(['npu-smi','info'], capture_output=True, text=True, timeout=25)
                with (attempt/'devices.jsonl').open('a') as monitor:
                    print(json.dumps(dict(at=time.time(), phase=phase, devices=status.stdout,
                                          code=status.returncode)), file=monitor)
                sample_at = time.monotonic()+30
                progress = [len(list((root/'seeds'/str(s)/'checkpoints').glob('step_*.json'))) for s in SEEDS]
                print('PROGRESS',phase,progress,round(deadline-time.time()),flush=True)
            time.sleep(2)
    finally:
        stop_processes(workers)


def child(args):
    import ctypes
    # A killed coordinator must not leave orphan workers holding the NPUs.
    parent = os.getppid()
    if (ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) or parent != os.getppid()
            or parent != int(os.environ['GSC_CONTROLLER'])):
        raise InterruptedError('Coordinator gone')
    fd = int(os.environ['GSC_LOCK'])
    if not os.path.samestat(os.fstat(fd), (args.root/'run.lock').stat()):
        raise RuntimeError('Wrong controller lock')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        import torch
        import torch_npu
        if dual():
            torch.use_deterministic_algorithms(True, warn_only=False)
        if 'GSC_ENGINEERING' in os.environ:
            entry, work, extra = json.loads(os.environ['GSC_ENGINEERING'])
            if (entry not in ('smoke11.py', 'probe11.py', 'eval_probe11.py', 'short_probe11.py')
                    or not Path(work).resolve().is_relative_to(args.root.resolve())):
                raise ValueError('Unexpected engineering job')
            import runpy
            script = RELEASE/'code'/entry
            sys.argv = [str(script), work, str(args.slot), *extra]
            runpy.run_path(str(script), run_name='__main__')
        elif args.child == 'gate':
            import gate11
            gate11.run(args.attempt, args.slot)
        else:
            from worker11 import run
            run(args.root, RELEASE, args.slot)
    except Exception as exc:
        transient = isinstance(exc, OSError) or (isinstance(exc, RuntimeError) and any(
            key in str(exc).lower() for key in ('device lost', 'device failure', 'device reset',
                                               'device error', 'device hang', 'heartbeat timeout')))
        publish(args.attempt/f'{args.child}_{args.slot}.error.json',
                dict(error=traceback.format_exc(), transient=transient, budget=isinstance(exc, TimeoutError)))
        raise


def complete(root, attempt, config, started):
    import stats11
    from worker11 import collect
    data = [collect(root, seed) for seed in SEEDS]
    options = {'error_bounds': config['error_bounds']} if 'error_bounds' in config else {}
    result = stats11.analyze(data, **options)
    report = attempt/'result'
    stats11.write_report(data, result, report)
    index = {}
    for path in sorted(report.rglob('*')):
        if path.is_file():
            index[str(path.relative_to(report))] = sha(path)
    publish(report/'run_manifest.json', dict(status='COMPLETE', files=index, execution=config,
            started=started, finished=time.time(), attempt=attempt.name, verdict=result['verdict']))
    if not (root/'result').exists():
        report.rename(root/'result')
    manifest = read(root/'result/run_manifest.json')
    if manifest['execution'] != config or any(sha(root/'result'/k) != v for k,v in manifest['files'].items()):
        raise ValueError('Incomplete result publication')
    for name in ('run_manifest.json','metrics.csv','report.md','figures','logs'):
        dest = root/name
        if not dest.exists():
            dest.symlink_to(Path('result')/name)
        if dest.resolve() != (root/'result'/name).resolve():
            raise ValueError('Unexpected result destination')
    publish(root/'complete.json', dict(sha256=sha(root/'run_manifest.json')))
    print('COMPLETE',root,flush=True)


def launch(root, config):
    started = config.get('window_start', time.time())
    root.mkdir(parents=True,exist_ok=True)
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.environ['GSC_LOCK'] = str(lock.fileno())
        publish(root/'execution_freeze.json',config)
        if (root/'stop.json').exists():
            raise RuntimeError('Refusing to resume after durable stop')
        if (root/'complete.json').exists():
            if read(root/'complete.json')['sha256'] != sha(root/'run_manifest.json'):
                raise ValueError('Completed manifest changed')
            manifest = read(root/'run_manifest.json')
            if (manifest.get('execution') != config
                    or any(sha(root/'result'/key) != value for key,value in manifest['files'].items())
                    or any((root/key).resolve() != (root/'result'/key).resolve()
                           for key in ('metrics.csv','report.md','figures','logs'))):
                raise ValueError('Completed evidence changed')
            print('ALREADY_COMPLETE')
            return
        if not (root/'allocation.json').exists():
            if (root/'attempts').exists():
                raise RuntimeError('Missing allocation clock')
            publish(root/'allocation.json',dict(started=started, end=started+config['runtime_seconds']))
        allocation = read(root/'allocation.json')
        if (allocation['end'] != allocation['started']+config['runtime_seconds']
                or ('window_start' in config and allocation['started'] != config['window_start'])):
            raise ValueError('Allocation deadline changed')
        attempt = root/'attempts'/uuid.uuid4().hex
        attempt.mkdir(parents=True)
        try:
            deadline = allocation['end']
            if time.time() >= deadline:
                raise TimeoutError('Allocation expired')
            signal.setitimer(signal.ITIMER_REAL, max(1, deadline-time.time()))
            status = verify_inputs(RELEASE)
            publish(attempt/'hardware.json', status)
            completed = len(list((root/'seeds').glob('*/checkpoints/step_*.json')))
            remaining = (96-completed)*2*596049920*4
            if status['free_bytes'] < remaining+(20<<30):
                raise RuntimeError('Insufficient durable disk space for remaining checkpoints')
            if not dual():
                run_phase('gate', attempt, root, deadline)
                if set(sum([read(attempt/f'gate_{s}.json')['widths'] for s in range(3)], [])) != {1,2,4,8}:
                    raise ValueError('Incomplete probability matrix')
            run_phase('train', attempt, root, deadline)
            complete(root, attempt, config, allocation['started'])
        except (InterruptedError, OSError) as exc:
            if isinstance(exc, TimeoutError):
                publish(root/'stop.json', dict(status='PARTIAL', attempt=attempt.name, reason=str(exc)))
            publish(attempt/'interruption.json', dict(error=traceback.format_exc(), time=time.time()))
            raise
        except Exception:
            publish(root/'stop.json', dict(status='FAILED', attempt=attempt.name, error=traceback.format_exc()))
            raise
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)


def interrupt(number, frame):
    if number == signal.SIGALRM:
        raise TimeoutError('Allocation expired')
    raise InterruptedError('Controller interrupted')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=FORMAL)
    parser.add_argument('--freeze-sha256')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--child')
    parser.add_argument('--slot',type=int,choices=(0,1,2))
    parser.add_argument('--attempt',type=Path)
    args = parser.parse_args()
    if args.child:
        if args.child == 'train':
            expected_root = FORMAL
            if dual() and args.root == EXPANDED:
                from expanded11 import validate_expanded
                config = validate_expanded(RELEASE, os.environ['GSC_FREEZE'])
                expected_root = EXPANDED
            elif dual():
                from six11 import validate_decision
                config = validate_decision(RELEASE, os.environ['GSC_FREEZE'])
            else:
                config = freeze_config(RELEASE,os.environ['GSC_FREEZE'])
            if args.root != expected_root or read(args.root/'execution_freeze.json') != config:
                raise ValueError('Worker freeze changed')
        child(args)
        return
    if args.check:
        verify_release(RELEASE)
        if args.freeze_sha256:
            freeze_config(RELEASE,args.freeze_sha256)
        print(json.dumps(verify_inputs(RELEASE),ensure_ascii=False))
        return
    if dual():
        parser.error('Use the six-device launch wrapper')
    if args.root != FORMAL:
        parser.error('Unexpected run directory')
    config = freeze_config(RELEASE,args.freeze_sha256)
    os.environ['GSC_FREEZE'] = args.freeze_sha256
    for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGALRM):
        signal.signal(number, interrupt)
    launch(args.root, config)


if __name__ == '__main__':
    main()
