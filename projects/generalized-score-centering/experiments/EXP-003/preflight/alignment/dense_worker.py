"""Single-request Qwen3 vLLM validation, with observable position and KV state."""
from functools import partial

import torch
from torch.nn import functional as F

import worker_ops as ops


def fixed_attention(query, key, value, width):
    end = key.size(2)
    start = end - query.size(2)
    if not 0 <= start < end <= width:
        raise RuntimeError('Context outside fixed-width bucket')
    query = F.pad(query, (0, 0, start, width-end))
    key = F.pad(key, (0, 0, 0, width-end))
    value = F.pad(value, (0, 0, 0, width-end))
    return ops.attention(query, key, value)[:, start:end]


def aligned(state, layer, q, k, v):
    def heads(x):
        return x.reshape(1, x.shape[0], -1, 128).transpose(1, 2)
    query, key, value = map(heads, (q, k, v))
    start = state['start']
    if start:
        old_k, old_v = state['kv'][layer]
        if old_k.size(2) != start:
            raise RuntimeError('Invalid KV offset')
        key = torch.cat((old_k, key), dim=2)
        value = torch.cat((old_v, value), dim=2)
    state['kv'][layer] = (key.clone(), value.clone())
    state['events'][-1]['kv'].append(key.size(2))
    if 'P' in state['mode']:
        return fixed_attention(query, key, value, state['width']).reshape_as(q)
    return ops.attention(query, key, value).reshape_as(q)


def rotary(state, table, positions, q, k):
    if state['layer'] == 0:
        pos = positions.cpu().tolist()
        state['start'] = pos[0]
        if pos != list(range(pos[0], pos[0]+len(pos))):
            raise RuntimeError('Expected one contiguous sequence')
        if not pos[0]:
            state['kv'].clear()
        state['events'].append(dict(positions=pos, previous_offset=state['offset'], kv=[]))
    state['layer'] = (state['layer'] + 1) % 28
    return ops.rotate(table, positions, q, k)


def record_ids(state, module, args):
    state['ids'].append(args[0].cpu().tolist())


def pad_forward(state, original, eos, input_ids, positions, intermediate_tensors=None,
                inputs_embeds=None, **kwargs):
    if 'F' not in state['mode']:
        return original(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
    if inputs_embeds is not None or intermediate_tensors is not None:
        raise ValueError('Only token-ID inputs are supported')
    start = int(positions[0].item())
    end = start + input_ids.numel()
    width = state['width']
    if end > width or positions.cpu().tolist() != list(range(start, end)):
        raise ValueError('Single sequence exceeds bucket or positions are discontiguous')
    if start == 0:
        state['history'] = input_ids.new_full((width,), eos)
        state['length'] = 0
    if state['length'] != start:
        raise ValueError('History mismatch')
    state['history'][start:end] = input_ids
    state['length'] = end
    all_pos = torch.arange(width, device=positions.device, dtype=positions.dtype)
    hidden = original(state['history'], all_pos, **kwargs)
    return hidden[start:end].contiguous()


class DenseWorker:
    def dense_setup(self, path, width):
        model = self.get_model()
        classes = ops.install(model, path)
        state = model.probe_state
        table = torch.load(path, map_location='cpu', weights_only=True)
        table = tuple(t.to(model.model.norm.weight.device) for t in table)
        state.update(width=width, layer=0, ids=[], events=[])
        model.forward = partial(pad_forward, state, model.forward, model.config.eos_token_id)
        model.model.embed_tokens.register_forward_pre_hook(partial(record_ids, state))
        for i, layer in enumerate(model.model.layers):
            layer.self_attn.rotary_emb.forward = partial(rotary, state, table)
            layer.self_attn.attn.forward = partial(aligned, state, i)
        return classes

    def dense_start(self, mode):
        model = self.get_model()
        ops.configure(model, mode, check=True)
        model.probe_state.update(layer=0, ids=[], events=[])

    def dense_end(self, path):
        model = self.get_model()
        ops.dump(model, path)
        state = model.probe_state
        return dict(ids=state['ids'], events=state['events'])
