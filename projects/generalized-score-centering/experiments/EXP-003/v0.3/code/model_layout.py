"""Derive contiguous whole-tensor ranges from Qwen3 named parameters."""
from bisect import bisect_left
from itertools import accumulate

from checkpoints import digest
from policy_storage import PARAMETERS


QWEN14_STAGES = ((0, 9), (9, 20), (20, 31), (31, 40))


def stage_parameter_map(model, stage):
    """Map a truncated Qwen3 module's local names to ordered full-model keys."""
    begin, end = QWEN14_STAGES[stage]
    if len(model.model.layers) != end - begin:
        raise ValueError('Unexpected stage layer count')
    names = {}
    for local, _ in model.named_parameters():
        if (local.startswith('model.embed_tokens.') and stage != 0 or
                local.startswith(('model.norm.', 'lm_head.')) and stage != 3):
            continue
        key = local
        if local.startswith('model.layers.'):
            _, _, layer, suffix = local.split('.', 3)
            key = f'model.layers.{begin + int(layer)}.{suffix}'
        names[local] = key
    return names


def split_named(model, ranks):
    # named_parameters de-duplicates tied embeddings, matching the saved FP32 masters.
    parameters = list(model.named_parameters())
    if type(ranks) is not int or not 1 <= ranks <= len(parameters):
        raise ValueError('Invalid whole-tensor partition count')
    sizes = list(accumulate((p.numel() for _, p in parameters), initial=0))
    if ranks == 4 and sizes[-1] == PARAMETERS['14B']:
        # Keep the embedding and head at opposite ends of the four stages.
        before = {key: i for i, (key, _) in enumerate(parameters)}
        edges = [0]
        for layer, _ in QWEN14_STAGES[1:]:
            edges.append(before[f'model.layers.{layer}.self_attn.q_proj.weight'])
        edges.append(len(parameters))
        for start, stop in zip(edges, edges[1:]):
            yield dict(parameters[start:stop])
        return
    start = 0
    for i in range(1, ranks):
        ideal = sizes[-1] * i / ranks
        mid = bisect_left(sizes, ideal)
        nearest = min((mid - 1, mid), key=lambda stop: abs(sizes[stop] - ideal))
        stop = max(start + 1, min(nearest, len(parameters) - (ranks - i)))
        yield dict(parameters[start:stop])
        start = stop
    yield dict(parameters[start:])


def inspect_layout(model, ranks):
    """No weights allocated. Shape fields come from each Qwen3 config.json."""
    import torch
    try:
        from transformers import Qwen3Config, Qwen3ForCausalLM
    except ImportError:
        from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    if model not in PARAMETERS:
        raise ValueError('Unknown model')
    small = model == '1.7B'
    cfg = Qwen3Config(hidden_size=2048 if small else 5120, num_hidden_layers=28 if small else 40,
                      intermediate_size=6144 if small else 17408, num_attention_heads=16 if small else 40,
                      vocab_size=151936, num_key_value_heads=8, head_dim=128, tie_word_embeddings=small)
    with torch.device('meta'):
        network = Qwen3ForCausalLM(cfg)
    cursor = 0
    shards = []
    layouts = []
    for rank, part in enumerate(split_named(network, ranks)):
        if not all(p.is_meta for p in part.values()):
            raise ValueError('Unexpected materialized tensor')
        count = sum(p.numel() for p in part.values())
        layouts.append([(name, tuple(p.shape)) for name, p in part.items()])
        shards.append(dict(rank=rank, start=cursor, stop=cursor+count, first=next(iter(part)),
                           last=next(reversed(part)), tensors=len(part), fp32_bytes=4*count))
        cursor += count
    if cursor != PARAMETERS[model]:
        raise ValueError('Unique parameter count mismatch')
    return dict(model=model, parameters=cursor, tensors=sum(s['tensors'] for s in shards),
                layout_sha256=digest(layouts), shards=shards)
