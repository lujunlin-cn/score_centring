"""Shared, shape-matched incremental policy for the two Ascend devices."""
import json
import os
from pathlib import Path

import torch

from build_data import digest, encode, sha
from verify_inputs import MODELS

DATA = Path('data')
VOCAB = 151936
ATOL = 2e-6


def seed_for(*keys):
    return int(digest(encode(keys))[:16], 16) & ((1 << 63) - 1)


def load(name, index, *, learner=None):
    import torch_npu
    from transformers import Qwen3ForCausalLM

    if os.environ.get('EXP002_PAIR') and torch.npu.device_count() != 2:
        raise RuntimeError('Expected two process-local NPUs per pair')
    torch.npu.set_device(index)
    info = json.loads((DATA / 'weights.json').read_text())[name]
    path = Path(info['path'])
    if path.name != name or any(sha(path / file) != value for file, value in info['sha256'].items()):
        raise ValueError('Input model changed')
    model = Qwen3ForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                             attn_implementation='eager')
    model = model.to(f'npu:{index}').eval()
    model.requires_grad_(index == 1 if learner is None else learner)
    return model


def incremental(model, inputs, past):
    out = model(input_ids=inputs, past_key_values=past, use_cache=True, logits_to_keep=1)
    return out.logits[:, -1, :].float(), out.past_key_values


def probabilities(logits):
    weights = logits.softmax(-1)
    return weights / weights.sum(dim=-1, keepdim=True)


def sample(model, inputs, past, rng):
    logits, past = incremental(model, inputs, past)
    q = probabilities(logits)
    draws = torch.multinomial(q, num_samples=1, generator=rng)
    return draws, q, past
