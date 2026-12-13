"""Smoke-test both local device pairs with the real checkpoint and engineering prompt."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

from build_data import CORPUS, MODELS, digest, record, rows, sha, validate_model
from preflight_8card import ROOT, make_manifest
from validate_8card_plan import validate_2x4
from verify_inputs import verify_inputs


def check_pair(model, output):
    from transformers import AutoTokenizer
    import policy

    policy.DATA = CORPUS / 'data'
    torch = policy.torch
    import torch_npu
    if torch.npu.device_count() != 2:
        raise RuntimeError('Expected two visible NPUs')
    prompt = rows(policy.DATA / f'{model}_smoke.jsonl')[0]
    info = json.loads((policy.DATA / 'weights.json').read_text())[model]
    tokenizer = AutoTokenizer.from_pretrained(info['path'], local_files_only=True)
    metadata = json.loads((policy.DATA / f'{model}.json').read_text())
    if tokenizer.decode(prompt) != metadata['example'] or tokenizer.eos_token_id != metadata['eos']:
        raise ValueError('Tokenizer mismatch')
    probabilities, devices = [], []
    with torch.no_grad():
        for index in range(2):
            net = policy.load(model, index, learner=False)
            inputs = torch.tensor([prompt], device=f'npu:{index}')
            logits, cache = policy.incremental(net, inputs, None)
            probs = policy.probabilities(logits).cpu()
            if probs.shape != (1, policy.VOCAB) or not torch.isfinite(probs).all():
                raise ValueError('Invalid probability distribution')
            probabilities.append(probs)
            devices.append(dict(device=str(inputs.device), name=torch.npu.get_device_name(index),
                                probability_sha256=digest(probs.numpy().tobytes()),
                                row_error=abs(probs.double().sum().item() - 1)))
            del net, cache, logits
            torch.npu.empty_cache()
    max_abs = (probabilities[0] - probabilities[1]).abs().max().item()
    if max(max_abs, *(item['row_error'] for item in devices)) > policy.ATOL:
        raise ValueError('Probability mismatch at prefill')
    record(output, dict(visible=os.environ['ASCEND_RT_VISIBLE_DEVICES'], devices=devices,
                        prompt_tokens=len(prompt), max_abs=max_abs, torch=torch.__version__))


def check_node(node, output):
    output.mkdir(parents=True, exist_ok=False)
    plan = validate_2x4(ROOT / 'device_plan_2x4.json')
    model = MODELS[node]
    verify_inputs(CORPUS / 'data')
    pins = json.loads((ROOT / 'code/model_pins.json').read_text())
    if validate_model(pins[node]) != json.loads((CORPUS / 'data/weights.json').read_text())[model]:
        raise ValueError('Unexpected model pin')
    smi = subprocess.check_output(['npu-smi', 'info'], text=True)
    if smi.count('910B2') != 4:
        raise RuntimeError('Expected four 910B2 devices')
    (output / 'devices.log').write_text(smi)
    pairs = []
    for pair in plan['local_pairs']:
        visible = ','.join(map(str, pair['devices']))
        report = output / f'pair_{pair["devices"][0]}.json'
        env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=visible, EXP002_PAIR=visible,
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4')
        subprocess.run([sys.executable, '-Bu', __file__, str(node), str(report), '--pair'],
                       check=True, env=env)
        pairs.append(json.loads(report.read_text()))
    result = dict(host=socket.gethostname(), node=node, model=model, pairs=pairs,
                  physical_ids=os.environ.get('ASCEND_VISIBLE_DEVICES'),
                  inputs=sha(ROOT / 'code/input_pins.json'), code=make_manifest(plan, '2x4')['code'],
                  prefill_only=True, training_updates=0)
    record(output / 'node.json', result)
    print('PREFILL_OK', model, [p['max_abs'] for p in pairs])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('node', type=int, choices=(0, 1))
    parser.add_argument('output', type=Path)
    parser.add_argument('--pair', action='store_true')
    args = parser.parse_args()
    if args.pair:
        check_pair(MODELS[args.node], args.output)
    else:
        check_node(args.node, args.output)
