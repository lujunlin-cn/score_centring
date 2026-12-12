"""Single-request Qwen3 vLLM validation, with observable position and KV state."""
from functools import partial

import torch

import worker_ops as ops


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
    return ops.attention(query, key, value).reshape_as(q)


def rotary(state, table, positions, q, k):
    if state['layer'] == 0:
        pos = positions.cpu().tolist()
        if pos[0] != state['offset'] or pos[-1] >= state['width']:
            raise RuntimeError('Invalid rotary offset or context length')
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


class DenseWorker:
    def dense_setup(self, path, width):
        model = self.get_model()
        classes = ops.install(model, path)
        state = model.probe_state
        table = torch.load(path, map_location='cpu', weights_only=True)
        table = tuple(t.to(model.model.norm.weight.device) for t in table)
        state.update(width=width, layer=0, ids=[], events=[])
        model.model.embed_tokens.register_forward_pre_hook(partial(record_ids, state))
        for i, layer in enumerate(model.model.layers):
            layer.self_attn.rotary_emb.forward = partial(rotary, state, table)
            layer.self_attn.attn.forward = partial(aligned, state, i)
        return classes

    def dense_start(self):
        model = self.get_model()
        ops.configure(model, 'NRMA', check=True)
        model.probe_state.update(layer=0, ids=[], events=[])

    def dense_end(self, path):
        model = self.get_model()
        ops.dump(model, path)
        state = model.probe_state
        return dict(ids=state['ids'], events=state['events'])
