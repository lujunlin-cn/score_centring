"""Identify numerical divergence and test individual controls on Qwen3 Dense."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import Qwen3ForCausalLM, AutoTokenizer

from probe import DEVICE, WEIGHTS, generate, sha256


def make_engine(path, vocab, extension='worker_ops.AlignmentWorker'):
    import os
    os.environ['EXP002_VLLM_CAPTURE'] = '1'
    from vllm_probability_capture import capture_sample_logprobs
    capture_sample_logprobs()
    from vllm import LLM
    return LLM(model=str(path), worker_extension_cls=extension,
               dtype='bfloat16', max_num_seqs=1, max_model_len=1536,
               max_num_batched_tokens=8192, max_logprobs=vocab,
               gpu_memory_utilization=0.35, enable_prefix_caching=False,
               disable_log_stats=True, enforce_eager=True)


def gap(x, y):
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Incompatible arrays')
    return float(np.max(np.abs(x-y)))


def hf_trace(model, ids):
    snapshots = {}
    handles = []
    def watch(module, name, before=False):
        def save(mod, inputs, output):
            snapshots[name] = (inputs[0] if before else output).detach().cpu().clone()
        handles.append(module.register_forward_hook(save))
    watch(model.model.embed_tokens, 'embed')
    for i, layer in enumerate(model.model.layers):
        watch(layer.input_layernorm, f'norm{i}')
    layer = model.model.layers[0]
    att = layer.self_attn
    for key in ('q', 'k', 'v'):
        watch(getattr(att, key + '_proj'), key)
    watch(att.q_norm, 'qn')
    watch(att.k_norm, 'kn')
    watch(att.o_proj, 'attn', True)
    watch(att.o_proj, 'o')
    watch(layer.post_attention_layernorm, 'post')
    watch(layer.mlp.down_proj, 'act', True)
    watch(layer.mlp, 'mlp')
    watch(model.model.norm, 'last')
    snapshots['logits'] = model(input_ids=torch.tensor([ids], device=DEVICE), use_cache=False,
                                logits_to_keep=1).logits.detach().cpu()
    for hook in handles:
        hook.remove()
    snapshots['qkv'] = torch.cat([snapshots.pop(k) for k in ('q', 'k', 'v')], dim=-1)
    return snapshots


def compare_trace(hf, vllm):
    result = {}
    for name, tensor in hf.items():
        actual = vllm[name].reshape(tensor.shape)
        difference = (actual.float() - tensor.float()).abs()
        result[name] = dict(max=difference.max().item(), nonzero=int(torch.count_nonzero(difference)),
                            numel=tensor.numel(), mean=difference.mean().item())
    return result


def request(engine, prefix, seed, limit, stops, vocab):
    ids, rows, errors = generate(engine, prefix, seed, limit, stops, vocab)
    return ids, np.stack(rows), max(errors)


def hf_prob(model, ids, keep):
    output = model(input_ids=torch.tensor([ids], device=DEVICE), logits_to_keep=keep, use_cache=False)
    return output.logits[0].float().softmax(-1).cpu().numpy()


def snapshot(engine, out):
    engine.collective_rpc('alignment_dump', args=(str(out),))
    return torch.load(out, map_location='cpu', weights_only=True)


@torch.no_grad()
def main(size, base, dest):
    dest.mkdir()
    data = json.loads((base / f'{size}.json').read_text())
    path = Path(data['model'])
    if sha256(path / 'model.safetensors') != WEIGHTS[size]:
        raise ValueError('Unexpected model hash')
    fixed, rollout = (data['cases'][k] for k in ('fixed', 'rollout'))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    stops = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|im_end|>')})
    vocab = data['config']['vocab_size']
    model = Qwen3ForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                             attn_implementation='eager').to(DEVICE).eval()
    table = model.model.rotary_emb(model.model.norm.weight, torch.arange(128, device=DEVICE)[None])
    table_path = dest / 'rope.pt'
    torch.save(tuple(x.cpu() for x in table), table_path)
    anchor = 6 if size == '0.6B' else 3
    def prefix(i):
        return fixed['prompt'] + fixed['targets'][:i]
    trace = hf_trace(model, prefix(anchor))
    saved = np.load(base / f'{size}_fixed_eager.npz')['prefix']
    saved_v = np.load(base / f'{size}_fixed_vllm.npy')
    report = {'size': size, 'anchor': anchor, 'modes': {}}
    engine = make_engine(path, vocab)
    try:
        report['classes'] = engine.collective_rpc('alignment_install', args=(str(table_path),))
        print('INSTALLED', report['classes'])
        for mode in ['', 'N', 'R', 'M', 'A', 'L', 'NR', 'NRM', 'NRMA', 'NRMAL']:
            name = mode or 'stock'
            engine.collective_rpc('alignment_configure', args=(mode, True, True))
            _, row, _ = request(engine, prefix(anchor), fixed['seeds'][anchor], 1, stops, vocab)
            tensors = snapshot(engine, dest / f'{name}.pt')
            comparisons = compare_trace(trace, tensors)
            values = {'trace': comparisons, 'anchor_diff': gap(row[0], saved[anchor]),
                      'anchor_capture': gap(row, tensors['direct'].numpy())}
            report['modes'][name] = values
            print('TRACE', size, name, values['anchor_diff'], {k: comparisons[k]['max'] for k in
                  ('embed','norm0','qkv','qn','attn','act','norm1','last','logits')})
            if mode in ('', 'NRMA', 'NRMAL'):
                engine.collective_rpc('alignment_configure', args=(mode, True, False))
                probs = np.stack([request(engine, prefix(i), seed, 1, stops, vocab)[1][0]
                                  for i, seed in enumerate(fixed['seeds'])])
                direct = snapshot(engine, dest / f'{name}_fixed.pt')['direct'].numpy()
                values['fixed'] = np.abs(probs - saved).max(axis=1).tolist()
                values['fixed_capture'] = gap(probs, direct)
                if not mode:
                    values['vllm_replay'] = gap(probs, saved_v)
                engine.collective_rpc('alignment_configure', args=(mode, True, False))
                ids, q, error = request(engine, rollout['prompt'], rollout['seeds'][0], 8, stops, vocab)
                direct = snapshot(engine, dest / f'{name}_rollout.pt')['direct'].numpy()
                p = hf_prob(model, rollout['prompt'] + ids[:-1], len(ids))
                values.update(ids=ids, rollout=np.abs(q - p).max(axis=1).tolist(),
                              rollout_capture=gap(q, direct), row_error=error)
                print('PATH', size, name, max(values['fixed']), max(values['rollout']),
                      values['fixed_capture'], values['rollout_capture'])
            (dest / f'{name}.json').write_text(json.dumps(values, allow_nan=False))
    finally:
        engine.llm_engine.engine_core.shutdown()
    (dest / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
