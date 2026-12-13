"""Measure differentiable HF eager replay tiling on the g02 smoke trace, with per-step FP32 probability checks."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time

BASE = Path('/root/work/hajimi2026')
CODE = BASE / 'releases/gsc06-formal-2210709/code'
GATE = Path('/root/work/filestorage/ckpt/exp002-v06/workspaces/exp002-v06-2x4-run001-g02')
NODE = int('worker' in socket.gethostname())
sys.path.insert(0, str(CODE))


def watch_phase():
    while True:
        try:
            state = json.loads((GATE / f'node_{NODE}/run_manifest.json').read_text())
            if (state['host'] != socket.gethostname() or state['status'] != 'RUNNING'
                    or state['stage'] != 'gradient'
                    or any((GATE / 'node_0/gradient/pair_0_1').glob('*_B_long.json'))):
                print('RELEASE_SPARE', flush=True)
                os._exit(3)
        except Exception:
            os._exit(4)
        time.sleep(1)


def forward(model, prompt, ids, width):
    result = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
    past = result.past_key_values
    logits = [result.logits[:, -1].float()]
    for start in range(0,len(ids)-1,width):
        inputs = ids[start:min(start+width,len(ids)-1),:,0].t().contiguous()
        result = model(input_ids=inputs, past_key_values=past, use_cache=True)
        past = result.past_key_values
        logits.extend(result.logits.transpose(0,1).contiguous().float().unbind(0))
    if len(logits) != len(ids):
        raise RuntimeError('Missing token')
    if model.training:
        raise RuntimeError('Expected eval mode')
    return logits


def digest(tensor):
    return hashlib.sha256(memoryview(tensor.detach().contiguous().cpu().numpy()).cast('B')).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('tag')
    parser.add_argument('--blocks', type=int, nargs='+',default=[32,16,8,4,2])
    parser.add_argument('--device', type=int,default=2,choices=(2,3))
    parser.add_argument('--width', type=int, default=2,choices=(1,2,4,8))
    parser.add_argument('--backward',action='store_true')
    args=parser.parse_args()
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=str(args.device), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    threading.Thread(target=watch_phase, daemon=True).start()
    os.chdir(GATE / f'node_{NODE}')
    from policy import MODELS, load, probabilities, torch
    from build_data import record
    from verify_inputs import verify_matrix
    from objective import objective, backward_fp32
    from gradient_gate import inspect
    from recovery_gate import tensor_digest
    name = MODELS[NODE]
    output = BASE / f'gsc06-block-{NODE}-{args.tag}'
    output.mkdir()
    parity = GATE / 'parity/merged'
    matrix = verify_matrix(parity)
    row, = [entry for entry in matrix if (entry['model'],entry['batch'],entry['length'])==(name,args.width,1024)]
    data = json.loads((parity / f'{name}_{args.width}.json').read_text())
    model = load(name,0,learner=args.backward)
    prompt = torch.tensor([data['prompt']]*args.width, device='npu:0')
    ids = torch.tensor(data['ids'],device=prompt.device).unsqueeze(-1)
    print('INPUT',name,args.width,prompt.shape,row['q_sha256'], flush=True)
    found = False
    for block in args.blocks:
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.npu.empty_cache()
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats(0)
        start = time.monotonic()
        logits = forward(model,prompt,ids,block)
        torch.npu.synchronize()
        elapsed = time.monotonic()-start
        with torch.no_grad():
            q = torch.stack([probabilities(z) for z in logits])
            checksum = digest(q)
        item = dict(model=name,batch=args.width,block=block,length=len(ids),forward_s=elapsed,
                    probability_hash=checksum,exact_probability=checksum==row['q_sha256'],
                    peak_bytes=torch.npu.max_memory_allocated(0))
        record(output/f'forward_{block}.json',item)
        print('FORWARD',block,elapsed,item['exact_probability'],checksum,item['peak_bytes'], flush=True)
        if item['exact_probability']:
            found=True
            if args.backward:
                factors = torch.tensor([[1.,-1.]*4]*len(ids),device=prompt.device)[:,:args.width]
                terms = [-(objective(z,ids[t],None,'A')*factors[t]).sum() for t,z in enumerate(logits)]
                print('LOSS',block,torch.stack(terms).sum().item(),flush=True)
                started = time.monotonic()
                grads = {}
                backward_fp32(model,terms,grads)
                torch.npu.synchronize()
                elapsed_b = time.monotonic()-started
                stats = inspect(model,grads)
                sha = tensor_digest(grads)
                result = dict(**item, loss=torch.stack(terms).detach().cpu().tolist(), gradient_sha256=sha,
                              stats=stats,backward_s=elapsed_b,backward_peak_bytes=torch.npu.max_memory_allocated(0))
                record(output/f'gradient_{block}.json',result)
                print('BACKWARD',block,stats['norm'],sha,elapsed_b,result['backward_peak_bytes'],flush=True)
                break
        del q, logits
    print('COMPLETE_ENGINEERING_SCAN',found,flush=True)


if __name__ == '__main__':
    main()
