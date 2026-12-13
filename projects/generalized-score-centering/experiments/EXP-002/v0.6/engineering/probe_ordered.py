"""Two-host engineering probe on the fixed width-two, eight-position smoke prefix.

Each host produces full BF16 segments while its NPU independently accumulates
those same tensors. Its peer checks the receipt, consumes the transfer in strict
order on the host CPU, and compares FP32 hashes. Only scratch BF16 payloads
are discarded after both sides have committed a matching receipt.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import time

ROOT = Path('/root/work/filestorage/ckpt/exp002-v06')
GATE = ROOT / 'workspaces/exp002-v06-2x4-run001-g03'
RELEASE = Path('/root/work/hajimi2026/releases/gsc06-g03-61f7c82')
FREEZE = '623cc39f4d9604c734567af82529c0eb758481d851561dbb1fab1cc3752809b2'
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(RELEASE/'code'))


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def publish(path, data):
    from training import publish as commit
    commit(path, data)
    print(datetime.now(timezone.utc).isoformat(), path.name, sha(path), flush=True)


def check_window(node):
    for index in range(2):
        state = read(GATE/f'node_{index}/run_manifest.json')
        if (state['execution_freeze'] != FREEZE or state['stage'] != 'recovery' or state['status'] != 'RUNNING'
                or [job['visible'] for job in state['jobs']['recovery']] != ['0,1']):
            raise RuntimeError('End of available engineering window')
        if index == node and state['host'] != socket.gethostname():
            raise RuntimeError('Wrong host')


def wait(path, peer):
    deadline = time.monotonic()+900
    while not path.exists():
        if (peer/'failed.json').exists() or time.monotonic() > deadline:
            raise RuntimeError(f'Peer failed or missing {path.name}')
        time.sleep(2)
    return read(path)


def produce(node, folder, model_name, arms, identity):
    from gradient_gate import sample_case, inspect
    from ordered_reduction import Microbatch, publish_microbatch, segment_vjps
    from policy import load, torch
    from recovery_gate import tensor_digest
    from verify_inputs import verify_matrix
    parity = GATE/'parity/merged'
    matrix = verify_matrix(parity)
    sampler, learner = load(model_name, 0), load(model_name, 1)
    prompt, ids, q, checksum = sample_case(sampler, model_name, 2, 8, matrix, parity)
    factors = torch.tensor([[1., -1.]]*8, device='npu:1')
    for arm in arms:
        check_window(node)
        job = Microbatch(identity, arm, 0, 0, 8)
        total = {}
        def capture():
            for ordinal, gradients in segment_vjps(learner, prompt, ids, q, factors, arm):
                for key, gradient in gradients.items():
                    if ordinal == 0:
                        total[key] = gradient.to(torch.float32, copy=True)
                    else:
                        total[key].add_(gradient)
                yield ordinal, gradients
        started = time.monotonic()
        receipt = publish_microbatch(folder, job, capture())
        torch.npu.synchronize(1)
        elapsed = time.monotonic()-started
        stats = inspect(learner, total)
        if stats['tensors'] != 310 or stats['elements'] != (596049920,1720574976)[node]:
            raise ValueError('Incomplete parameter coverage')
        size = sum(p.stat().st_size for p in job.path(folder).glob('*.bf16'))
        if size != stats['elements']*2*8:
            raise ValueError('Payload length mismatch')
        report = dict(job=vars(job), model=model_name, width=2, arm=arm, receipt=receipt, q_sha256=checksum,
                      bytes=size, produce_s=elapsed, fp32=tensor_digest(total), stats=stats)
        publish(folder/f'{arm}_sent.json',report)
        print('SENT',model_name,arm,size,elapsed,report['fp32'],flush=True)
        del total


def consume(peer, folder, model_name, arms, identity):
    from ordered_reduction import Microbatch, OrderedReducer
    from policy import torch
    from recovery_gate import tensor_digest
    for arm in arms:
        sent = wait(peer/f'{arm}_sent.json', peer)
        job = Microbatch(identity, arm, 0, 0, 8)
        if sent['model'] != model_name or sent['job'] != vars(job) or sent['width'] != 2:
            raise ValueError('Wrong transfer identity')
        manifest = job.path(peer)/'ready.json'
        if sha(manifest) != sent['receipt']:
            raise ValueError('Changed transfer manifest')
        layout = read(manifest)['layout']
        class HostLayout:
            def named_parameters(self):
                for key,shape in layout:
                    yield key,torch.empty(shape,dtype=torch.bfloat16,device='cpu')
        reducer = OrderedReducer(HostLayout(), [job])
        started = time.monotonic()
        reducer.consume(peer, job, expected_sha256=sent['receipt'])
        totals = reducer.finish()
        elapsed = time.monotonic()-started
        fingerprint = tensor_digest(totals)
        result = dict(producer=sha(peer/f'{arm}_sent.json'), model=model_name, arm=arm, width=2,
                      fp32=fingerprint, matched=sent['fp32']==fingerprint, consume_s=elapsed,
                      bytes=sent['bytes'], tensors=len(totals), cpu_threads=torch.get_num_threads())
        publish(folder/f'{arm}_received.json',result)
        print('RECEIVED',model_name,arm,elapsed,result['matched'],flush=True)
        if not result['matched']:
            raise ValueError('FP32 digest changed after ordered CPU accumulation')
        del totals, reducer


def run(node, target):
    check_window(node)
    if sha(RELEASE/'gate_freeze_g03.json') != FREEZE:
        raise ValueError('Different g03 release')
    freeze = read(RELEASE/'gate_freeze_g03.json')
    for name, expected in freeze['files'].items():
        if sha(RELEASE/name) != expected:
            raise ValueError(name)
    if shutil.disk_usage(ROOT).free < 96*1024**3:
        raise RuntimeError('Insufficient temporary transfer space')
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES='2,3', EXP002_PAIR='2,3', OMP_NUM_THREADS='8',
                      OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    os.chdir(GATE/f'node_{node}')
    folder = target/f'node_{node}'
    peer = target/f'node_{1-node}'
    folder.mkdir(parents=True)
    try:
        from policy import MODELS, torch
        from reward_gate import arms
        stamp = {path:sha(HERE/path) for path in ('ordered_reduction.py','probe_ordered.py')}
        identity = dict(name=target.name, freeze=FREEZE, code=stamp, pair='2,3', training_updates=0)
        publish(folder/'start.json',dict(identity, host=socket.gethostname(), cpu_threads=torch.get_num_threads()))
        other = wait(peer/'start.json',peer)
        if any(other[k]!=v for k,v in identity.items()) or other['host'] != freeze['hosts'][1-node]:
            raise ValueError('Probe identity mismatch')
        check_window(node)
        model, opposite = MODELS[node], MODELS[1-node]
        produce(node,folder,model,arms(model),f'{target.name}-{model}')
        gc.collect()
        torch.npu.empty_cache()
        consume(peer,folder,opposite,arms(opposite),f'{target.name}-{opposite}')
        for arm in arms(model):
            result = wait(peer/f'{arm}_received.json',peer)
            sent = folder/f'{arm}_sent.json'
            if not result['matched'] or result['producer'] != sha(sent) or result['fp32'] != read(sent)['fp32']:
                raise ValueError('Missing matching cross-container receipt')
        publish(folder/'verified.json',dict(identity, model=model, verified=list(arms(model))))
        wait(peer/'verified.json',peer)
        from ordered_reduction import Microbatch
        for arm in arms(model):
            scratch = Microbatch(f'{target.name}-{model}',arm,0,0,8).path(folder)
            for ordinal in range(8):
                (scratch/f'{ordinal}.bf16').unlink()
    except BaseException as error:
        with (folder/'failed.json').open('x') as out:
            json.dump(dict(error=repr(error)),out)
        raise


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('node', type=int, choices=(0,1))
    parser.add_argument('label')
    args=parser.parse_args()
    if not re.fullmatch('[a-z0-9-]{1,32}',args.label):
        parser.error('Use a new engineering run label')
    run(args.node,ROOT/('engineering-order-'+args.label))
