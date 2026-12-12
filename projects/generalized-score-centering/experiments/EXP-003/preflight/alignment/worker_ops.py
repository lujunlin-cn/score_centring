"""Process-local Qwen3 operator controls for single-sequence vLLM preflight."""
from functools import partial

import torch
from torch.nn import functional as F


def rms(module, x, residual=None):
    value = x if residual is None else x + residual
    fp = value.float()
    normed = fp * torch.rsqrt(fp.pow(2).mean(-1, keepdim=True) + module.variance_epsilon)
    out = module.weight * normed.to(value.dtype)
    return out if residual is None else (out, value)


def swiglu(x):
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up


def rotate(table, positions, q, k):
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    cos, sin = (t[:, positions.long()] for t in table)
    def heads(x):
        return x.reshape(1, x.shape[0], -1, 128).transpose(1, 2)
    a, b = apply_rotary_pos_emb(heads(q), heads(k), cos, sin)
    return a.transpose(1, 2).reshape_as(q), b.transpose(1, 2).reshape_as(k)


def attention(q, k, v, mask=None):
    # Qwen3 0.6B/1.7B both use 16 query heads and 8 KV heads.
    keys = k.repeat_interleave(2, dim=1)
    values = v.repeat_interleave(2, dim=1)
    score = torch.matmul(q, keys.transpose(2, 3)) * (128 ** -0.5)
    if mask is None:
        mask = torch.full((q.size(2), k.size(2)), torch.finfo(q.dtype).min,
                          dtype=q.dtype, device=q.device).triu(1 + k.size(2) - q.size(2))
    probs = (score + mask).softmax(dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(probs, values).transpose(1, 2).contiguous()


def v_attention(state, layer, q, k, v):
    def heads(x):
        return x.reshape(1, x.shape[0], -1, 128).transpose(1, 2)
    query, key, value = map(heads, (q, k, v))
    if state['offset']:
        old_k, old_v = state['kv'][layer]
        if old_k.shape[2] != state['offset']:
            raise RuntimeError('Single-sequence KV offset changed')
        key = torch.cat((old_k, key), dim=2)
        value = torch.cat((old_v, value), dim=2)
    state['kv'][layer] = (key.clone(), value.clone())
    return attention(query, key, value).reshape_as(q)


def split_linear(module, widths, x):
    return torch.cat([F.linear(x, w) for w in module.weight.split(widths, dim=0)], dim=-1), None


def dispatch(state, key, original, alternate, *args, **kwargs):
    func = alternate if key in state['mode'] else original
    return func(*args, **kwargs)


def change(module, state, key, alternate):
    module.forward = partial(dispatch, state, key, module.forward, alternate)


def capture(state, key, module, inputs, output):
    if not state['trace']:
        return
    tensor = output[0] if isinstance(output, tuple) else output
    state['trace_values'][key] = tensor.detach().clone()


def track_inputs(state, module, args, kwargs):
    positions = kwargs['positions'] if 'positions' in kwargs else args[0]
    if 'A' in state['mode']:
        pos = positions.cpu().tolist()
        if pos != list(range(pos[0], pos[0] + len(pos))):
            raise RuntimeError('Single unpadded contiguous request required')
        state['offset'] = pos[0]
        if not pos[0]:
            state['kv'].clear()


def after_logits(state, module, inputs, logits):
    if state['check']:
        state['direct'].append(logits.detach().float().softmax(-1).clone())
    if state['trace']:
        state['trace_values']['logits'] = logits.detach().clone()


def install(model, table_path):
    if model.config.model_type != 'qwen3' or model.config.num_attention_heads != 16:
        raise RuntimeError('Expected the Qwen3 Dense fixture')
    state = dict(mode='', direct=[], check=False, trace=False, trace_values={}, kv={}, offset=0)
    model.probe_state = state
    table = torch.load(table_path, map_location='cpu', weights_only=True)
    table = tuple(t.to(model.model.norm.weight.device) for t in table)
    model.model.layers[0].self_attn.register_forward_pre_hook(partial(track_inputs, state), with_kwargs=True)
    model.logits_processor.register_forward_hook(partial(after_logits, state))
    def watch(module, key):
        module.register_forward_hook(partial(capture, state, key))
    watch(model.model.embed_tokens, 'embed')
    norms = [model.model.norm]
    ropes = set()
    for i, layer in enumerate(model.model.layers):
        att = layer.self_attn
        mlp = layer.mlp
        norms.extend([layer.input_layernorm, layer.post_attention_layernorm, att.q_norm, att.k_norm])
        if att.rotary_emb not in ropes:
            change(att.rotary_emb, state, 'R', partial(rotate, table))
            ropes.add(att.rotary_emb)
        change(att.attn, state, 'A', partial(v_attention, state, i))
        change(mlp.act_fn, state, 'M', swiglu)
        change(att.qkv_proj, state, 'L', partial(split_linear, att.qkv_proj, [2048, 1024, 1024]))
        change(mlp.gate_up_proj, state, 'L', partial(split_linear, mlp.gate_up_proj, model.config.intermediate_size))
        watch(layer.input_layernorm, f'norm{i}')
        if i == 0:
            for key, module in [('qkv', att.qkv_proj), ('qn', att.q_norm), ('kn', att.k_norm),
                                ('attn', att.attn), ('o', att.o_proj), ('post', layer.post_attention_layernorm),
                                ('act', mlp.act_fn), ('mlp', mlp.down_proj)]:
                watch(module, key)
    for module in norms:
        change(module, state, 'N', partial(rms, module))
    watch(model.model.norm, 'last')
    return [type(x).__name__ for x in (model, norms[0], att.rotary_emb, att.attn, mlp.act_fn)]


def configure(model, mode, check=False, trace=False):
    state = model.probe_state
    state.update(mode=mode, check=check, trace=trace, direct=[], trace_values={}, kv={})


def dump(model, path):
    state = model.probe_state
    values = {k: v.cpu() for k, v in state['trace_values'].items()}
    if state['direct']:
        values['direct'] = torch.cat(state['direct'], dim=0).cpu()
    torch.save(values, path)


class AlignmentWorker:
    def alignment_install(self, table_path):
        return install(self.get_model(), table_path)

    def alignment_configure(self, mode, check, trace):
        configure(self.get_model(), mode, check, trace)

    def alignment_dump(self, path):
        dump(self.get_model(), path)
