"""Compare incremental vLLM with differentiable, causally padded HF replay."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import Qwen3ForCausalLM, AutoTokenizer

from path_probe import make_engine, request, gap
from probe import DEVICE, WEIGHTS, sha256, ATOL

WIDTH = 128


def learner_logits(model, prompt, ids, width=None):
    tokens = prompt + ids[:-1]
    if width is not None:
        if len(tokens) > width:
            raise ValueError('Sequence length exceeds the shared bucket')
        tokens += [model.config.eos_token_id] * (width-len(tokens))
    positions = torch.arange(len(prompt)-1, len(prompt)-1+len(ids), device=DEVICE)
    inputs = torch.tensor([tokens], device=DEVICE)
    return model(input_ids=inputs, use_cache=False, logits_to_keep=positions).logits[0].float()


def check_padded(ev, prompt, ids, case, width):
    if len(ev['ids']) != len(ids):
        raise RuntimeError('Unexpected padded history length')
    for i, tokens in enumerate(ev['ids']):
        prefix = prompt + ids[:i]
        if len(tokens) != width or tokens[:len(prefix)] != prefix:
            raise RuntimeError('Incorrect left prefix in padded path')


def check_events(events, prompt, ids):
    expected = [prompt] + [[x] for x in ids[:-1]]
    if events['ids'] != expected or len(events['events']) != len(ids):
        raise RuntimeError(f'Incorrect incremental inputs {events}')
    for i, event in enumerate(events['events']):
        n = len(prompt) + i
        pos = list(range(n)) if i == 0 else [n-1]
        if event['positions'] != pos or event['kv'] != [n]*28:
            raise RuntimeError(f'KV history mismatch {i} {event}')


def cached_logits(model, prompt, ids):
    past = None
    logits = []
    for i in range(len(ids)):
        tokens = prompt if i == 0 else ids[i-1:i]
        output = model(input_ids=torch.tensor([tokens], device=DEVICE), past_key_values=past,
                       use_cache=True, logits_to_keep=1)
        past = output.past_key_values
        logits.append(output.logits[0, -1].float())
    return torch.stack(logits)


def check_gradient(model, prompt, ids, width):
    with torch.enable_grad():
        logits = learner_logits(model, prompt, ids, width) if width else cached_logits(model, prompt, ids)
        loss = -logits.log_softmax(-1)[-1, ids[-1]]
        param = model.model.layers[0].self_attn.q_proj.weight
        grad, = torch.autograd.grad(loss, param)
        norm = grad.float().norm().item()
        if not np.isfinite(norm) or not norm > 0:
            raise RuntimeError('Unusable first layer gradient')
        return norm, logits.detach().softmax(-1).cpu().numpy()


@torch.no_grad()
def main(size, base, dest):
    dest.mkdir()
    data = json.loads((base / f'{size}.json').read_text())
    path = Path(data['model'])
    if sha256(path / 'model.safetensors') != WEIGHTS[size]:
        raise ValueError('Unexpected model hash')
    fixed, rollout = (data['cases'][k] for k in ('fixed','rollout'))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    stops = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|im_end|>')})
    vocab = data['config']['vocab_size']
    model = Qwen3ForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                             attn_implementation='eager').to(DEVICE).eval()
    table = model.model.rotary_emb(model.model.norm.weight, torch.arange(WIDTH, device=DEVICE)[None])
    table_path = dest / 'rope.pt'
    torch.save(tuple(x.cpu() for x in table), table_path)
    report = dict(size=size, width=WIDTH, cases={})
    engine = make_engine(path, vocab, 'dense_worker.DenseWorker')
    try:
        engine.collective_rpc('dense_setup', args=(str(table_path), WIDTH))
        for mode in ('NRMA', 'NRMAF'):
            width = WIDTH if 'F' in mode else None
            for case, limit, seed in [('rollout',8,rollout['seeds'][0]), ('fixed',1,0),
                                      ('long',32,73181), ('repeat',8,rollout['seeds'][0])]:
                key = mode + '_' + case
                engine.collective_rpc('dense_start', args=(mode,))
                if case == 'fixed':
                    prompt, ids = fixed['prompt'], fixed['targets']
                    rows, refs, errors = [], [], []
                    for i, s in enumerate(fixed['seeds']):
                        prefix = prompt + ids[:i]
                        _, one, err = request(engine, prefix, s, 1, stops, vocab)
                        rows.append(one[0])
                        errors.append(err)
                        refs.append(learner_logits(model, prefix, [ids[i]], width).softmax(-1)[0].cpu().numpy())
                    q, p, error = np.stack(rows), np.stack(refs), max(errors)
                else:
                    prompt = rollout['prompt'] if case != 'long' else fixed['prompt']
                    ids, q, error = request(engine, prompt, seed, limit, stops, vocab)
                    logits = learner_logits(model, prompt, ids, width) if width else cached_logits(model, prompt, ids)
                    p = logits.softmax(-1).cpu().numpy()
                outfile = dest / f'{key}.pt'
                ev, = engine.collective_rpc('dense_end', args=(str(outfile),))
                if width:
                    check_padded(ev, prompt, ids, case, width)
                elif case != 'fixed':
                    check_events(ev, prompt, ids)
                else:
                    if ev['ids'] != [prompt + ids[:i] for i in range(len(ids))]:
                        raise RuntimeError('Unexpected fixed prefix')
                direct = torch.load(outfile, map_location='cpu', weights_only=True)['direct'].numpy()
                if q.shape != p.shape or q.shape != (len(ids), vocab) or not np.isfinite(p).all():
                    raise RuntimeError('Unexpected probability tensor')
                ref = learner_logits(model, prompt, ids).softmax(-1).cpu().numpy()
                np.savez(dest / f'{key}.npz', q=q, p=p, direct=direct, unpadded=ref)
                diff = np.abs(q-p).max(axis=1)
                a = q.astype(np.float64)
                b = p.astype(np.float64)
                a /= a.sum(axis=1, keepdims=True)
                b /= b.sum(axis=1, keepdims=True)
                record = dict(ids=ids, prompt=prompt, seed=seed if case != 'fixed' else fixed['seeds'],
                              events=ev['events'], max_abs=float(diff.max()), errors=diff.tolist(),
                              capture=gap(q,direct), direct=gap(direct,p), vs_unpadded=gap(p,ref),
                              row_error=error, top1_changes=int((q.argmax(1)!=p.argmax(1)).sum()),
                              mean_bias_sq=float(np.mean(np.sum((a-b)**2, axis=1))),
                              mean_var_trace=float(np.mean(1-np.sum(a*a, axis=1))),
                              q_sha256=hashlib.sha256(q.tobytes()).hexdigest())
                if case == 'rollout':
                    norm, with_graph = check_gradient(model, prompt, ids, width)
                    record['first_grad_norm'] = norm
                    record['grad_forward_error'] = gap(with_graph, p)
                if case == 'repeat':
                    prior = report['cases'][mode+'_rollout']
                    if prior['q_sha256'] != record['q_sha256'] or prior['ids'] != ids:
                        raise RuntimeError('Replay mismatch')
                record['pass'] = max(record[k] for k in ('max_abs','capture','direct','row_error')) <= ATOL
                report['cases'][key] = record
                print('RESULT', size, key, len(ids), record['max_abs'], record['direct'], record['vs_unpadded'],
                      [e['previous_offset'] for e in ev['events'][:3]], flush=True)
                (dest / 'summary.json').write_text(json.dumps(report, allow_nan=False))
    finally:
        engine.llm_engine.engine_core.shutdown()


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
