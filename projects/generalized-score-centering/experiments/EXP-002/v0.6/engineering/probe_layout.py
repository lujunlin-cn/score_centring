"""Isolated teacher-forced shape benchmark on archived author_smoke tokens only."""
import argparse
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


def guard():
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('tag')
    parser.add_argument('--length', type=int, default=129)
    parser.add_argument('--width', type=int, default=2, choices=(1,2,4,8))
    args = parser.parse_args()
    if not 2 <= args.length <= 1024:
        raise ValueError('Unsupported length')
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES='2', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    threading.Thread(target=guard, daemon=True).start()
    os.chdir(GATE / f'node_{NODE}')
    from policy import MODELS, load, probabilities, torch
    from build_data import record
    from verify_inputs import verify_matrix
    name = MODELS[NODE]
    output = BASE / f'gsc06-layout-{NODE}-{args.tag}'
    output.mkdir()
    parity = GATE / 'parity/merged'
    verify_matrix(parity)
    data = json.loads((parity / f'{name}_{args.width}.json').read_text())
    prompt = torch.tensor([data['prompt']]*args.width, device='npu:0')
    ids = torch.tensor(data['ids'][:args.length], device=prompt.device).t().contiguous()
    model = load(name,0,learner=False)
    print('INPUT',name, args.width, args.length, prompt.shape, flush=True)

    @torch.no_grad()
    def forward(block):
        torch.npu.synchronize()
        started = time.monotonic()
        prefill = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
        past = prefill.past_key_values
        logits = [prefill.logits]
        hidden = []
        for begin in range(0,args.length-1,block):
            x = ids[:,begin:min(begin+block,args.length-1)].contiguous()
            result = model(input_ids=x,past_key_values=past,use_cache=True,output_hidden_states=True)
            past = result.past_key_values
            logits.append(result.logits)
            hidden.append(torch.stack(result.hidden_states))
        torch.npu.synchronize()
        elapsed = time.monotonic()-started
        return elapsed,torch.cat(logits,dim=1),torch.cat(hidden,dim=2)

    runtime, reference, layers = forward(1)
    reference_p = torch.stack([probabilities(x.float()) for x in reference.unbind(1)],1)
    print('BASE',runtime,flush=True)
    results = []
    for block in (128,32,16,8,4,2):
        elapsed, logits, vectors = forward(block)
        measured = torch.stack([probabilities(x.float()) for x in logits.unbind(1)],1)
        error = (measured-reference_p).abs().amax(-1)
        entry = dict(model=name, block=block, length=args.length, batch=args.width, reference_s=runtime,
                     elapsed_s=elapsed, max_probability_difference=error.max().item(),
                     differing_logits=(logits!=reference).sum().item(),
                     hidden_mismatches=(vectors!=layers).sum((1,2,3)).cpu().tolist(),
                     per_step=error.amax(0).cpu().tolist())
        print('CANDIDATE',block,elapsed,entry['max_probability_difference'],entry['differing_logits'],
              entry['hidden_mismatches'][:6],flush=True)
        results.append(entry)
    record(output/'results.json',results)


if __name__ == '__main__':
    main()
