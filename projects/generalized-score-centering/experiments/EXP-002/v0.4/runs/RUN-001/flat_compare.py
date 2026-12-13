"""Compare the two Git releases on unused pairs before the g02 reward gate."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tarfile
import time

BASE = Path('/root/work/hajimi2026/releases')
FLAT = BASE / 'gsc04-1a70ac3'
ORIGINAL = BASE / 'gsc04-0e60d21'
GATE = Path('/root/work/filestorage/ckpt/exp002-v04/workspaces/exp002-v04-2x4-run001-g02')


def verify(path, checksum):
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(path)


def install():
    archive = FLAT.with_suffix('.tar.gz')
    verify(archive, 'd6c4b0d81d1ab4fac4e4bc6303e1d0f5e256f6042243b695349f0f84bf7ceeb6')
    if not FLAT.exists():
        FLAT.mkdir()
        with tarfile.open(archive) as package:
            package.extractall(FLAT, filter='data')
    for root, checksum in [(FLAT,'b524ce2269e3196196dcb39362e1e1c1bb83b1e2c91bc011ab7e33fe172dd73c'),
                           (ORIGINAL,'f4c4b0c344cefbeb518f0b640f2d7a24b49e64c1ab8e17ad0555165df6027bca')]:
        verify(root/'release.json', checksum)
        for name, value in json.loads((root/'release.json').read_bytes())['files'].items():
            verify(root/name, value)


def available():
    node = GATE/'node_0'
    state = json.loads((node/'run_manifest.json').read_bytes())
    return (state['stage'] == 'gradient' and state['status'] == 'RUNNING'
            and not (node/'gradient/pair_0_1/Qwen3-0.6B_1_B_long.json').exists())


def compare(node):
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES='2,3', EXP002_PAIR='2,3', HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
    sys.path.insert(0, str(FLAT/'code'))
    from build_data import CORPUS
    from gradient_gate import inspect, sample_case, verify_matrix
    import objective
    from policy import MODELS, load, torch
    spec = importlib.util.spec_from_file_location('original', ORIGINAL/'code/objective.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    os.chdir(CORPUS)
    folder = GATE/'parity/merged'
    matrix = verify_matrix(folder)
    name, arm = MODELS[node], ('B', 'A')[node]
    sampler, learner = load(name, 0), load(name, 1)
    for length in (8, 35, 128):
        prompt, ids, q, qhash = sample_case(sampler, name, 8, length, matrix, folder)
        factors = torch.tensor([[1., -1.]*4]*length, device='npu:1')
        reference = None
        for module in (original, objective):
            torch.npu.reset_peak_memory_stats(1)
            start = time.monotonic()
            terms = module.replay(learner, prompt, ids, q, factors, arm)
            loss = torch.stack(terms).sum().item()
            allocated = torch.npu.memory_allocated(1)
            gradients = {}
            module.backward_fp32(learner, terms, gradients)
            torch.npu.synchronize(1)
            peak, elapsed = torch.npu.max_memory_allocated(1), time.monotonic()-start
            stats = inspect(learner, gradients, reference)
            print(json.dumps(dict(model=name, arm=arm, length=length, q_sha256=qhash, loss=loss,
                                  flat=module is objective, norm=stats['norm'], tensors=stats['tensors'],
                                  relative=stats.get('rel_l2'), allocated=allocated, peak=peak, seconds=elapsed)), flush=True)
            if reference is None:
                original_loss = loss
                reference = {k: v.cpu() for k, v in gradients.items()}
            elif stats['rel_l2'] != 0 or loss != original_loss:
                raise ValueError('KV layout changed loss or gradients')
            del terms, gradients
        del reference, prompt, ids, q


if __name__ == '__main__':
    install()
    if sys.argv[1] == 'install':
        print('Verified both releases')
    else:
        node = int(sys.argv[1])
        if socket.gethostname() != json.loads((GATE/f'node_{node}/run_manifest.json').read_bytes())['host']:
            raise RuntimeError('Incorrect host')
        if len(sys.argv) > 2:
            compare(node)
        elif available():
            with subprocess.Popen([sys.executable, '-Bu', __file__, str(node), 'child']) as child:
                while child.poll() is None:
                    if not available():
                        print('Releasing pair for g02', flush=True)
                        child.terminate()
                        child.wait()
                        break
                    time.sleep(1)
                else:
                    sys.exit(child.returncode)
        else:
            print('Pair needed by g02')
