import argparse
import os
from pathlib import Path
import sys

RELEASE = Path('/root/work/hajimi2026/releases/gsc14-7f8a90178d68')
sys.path.insert(0, str(RELEASE / 'code'))
import job14

SMOKE_BASE = Path('/root/work/filestorage/ckpt/exp002-v14')
DEV_BASE = Path('/root/work/filestorage/ckpt/exp002-v14-retry2')
job14.BASE = SMOKE_BASE
job14.SCRIPT = Path(__file__).resolve()

parser = argparse.ArgumentParser()
parser.add_argument('mode', choices=('development',))
parser.add_argument('release')
parser.add_argument('--name', required=True)
parser.add_argument('--deadline', type=int, required=True)
parser.add_argument('--review', required=True)
parser.add_argument('--smoke', required=True)
parser.add_argument('--slot', type=int, choices=range(3))
parser.add_argument('--stage', choices=('development',))
args = parser.parse_args()

if args.name != 'RUN-003' or args.smoke != 'RUN-006':
    raise SystemExit('Invalid retry identity')
if not 0 < job14.time.time() < args.deadline <= job14.CUTOFF:
    raise SystemExit('Invalid deadline')

os.environ.update(
    GSC_LAYOUT='six', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
    OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='6', TOKENIZERS_PARALLELISM='false',
    EXP002_JAX_ROOT='/root/work/filestorage/hajimi2026/runtime-v14-jax072/jax_cpu',
    EXP002_LOSSES='/root/work/filestorage/hajimi2026/runtime-v14-jax072/losses.py',
    GSC_DEADLINE=str(args.deadline),
)
os.chdir(job14.CORPUS)
manifest = job14.verify_release(args.release)
root = DEV_BASE / 'development' / args.name
root.mkdir(parents=True, exist_ok=True)
if args.slot is not None:
    job14.worker(args, root)
else:
    with (root / 'run.lock').open('a+b') as lock:
        job14.fcntl.flock(lock, job14.fcntl.LOCK_EX | job14.fcntl.LOCK_NB)
        import signal
        signal.signal(signal.SIGTERM, job14.interrupt)
        signal.signal(signal.SIGALRM, job14.interrupt)
        job14.signal.setitimer(job14.signal.ITIMER_REAL, args.deadline - job14.time.time())
        try:
            job14.controller(args, root, lock, manifest)
        finally:
            job14.signal.setitimer(job14.signal.ITIMER_REAL, 0)
