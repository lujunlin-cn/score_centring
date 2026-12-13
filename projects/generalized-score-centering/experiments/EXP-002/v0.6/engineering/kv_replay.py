"""Preserve all forward graph edges, storing repeated K/V operands as prefixes of the last one."""
import torch

from interfaces import advantages
from objective import backward_fp32, replay


class PrefixStorage:
    """Own the backward payloads for exactly one incremental replay."""
    def __init__(self, config, prompt, length):
        self.batch, self.prompt = prompt.shape
        self.heads = config.num_attention_heads
        self.dim = config.head_dim
        self.slots = 2 * config.num_hidden_layers
        self.history = [None] * self.slots
        self.expected = self.slots * (length - 1)
        self.count = 0
        self.errors = []

    def pack(self, tensor):
        value = tensor.detach()
        if value.ndim != 4 or value.dtype != torch.bfloat16 or value.shape[:2] != (self.batch, self.heads):
            return value
        step, slot = divmod(self.count, self.slots)
        extent = self.prompt + step + 1
        if slot % 2 == 0:
            value = value.transpose(-1, -2)
        if value.shape[-2:] != (extent, self.dim) or not value.is_contiguous():
            return tensor.detach()
        previous = self.history[slot]
        if previous is not None:
            old = value[:, :, :-1]
            self.errors.append((old.view(torch.int16) != previous.view(torch.int16)).any())
        self.history[slot] = value
        self.count += 1
        return slot, extent

    def unpack(self, handle):
        if isinstance(handle, torch.Tensor):
            return handle
        slot, extent = handle
        value = self.history[slot][:, :, :extent].contiguous()
        return value if slot % 2 else value.transpose(-1, -2)

    def verify(self):
        if self.count != self.expected or (self.errors and torch.stack(self.errors).any().item()):
            raise ValueError(f'KV prefix mismatch or unexpected layout {self.count} / {self.expected}')
        self.errors.clear()


def prefix_replay(model, prompt, tokens, q, factors, arm, *, trace=False):
    storage = PrefixStorage(model.config, prompt, len(tokens))
    with torch.autograd.graph.saved_tensors_hooks(storage.pack, storage.unpack):
        terms = replay(model, prompt, tokens, q, factors, arm, blocks=(), trace=trace)
    storage.verify()
    return terms


def accumulate_prefix(learner, prompt, parts, rewards, arm, accumulated):
    device = next(learner.parameters()).device
    advantage = torch.tensor(advantages(rewards), dtype=torch.float32, device=device)
    start = 0
    for ids, q, lengths in parts:
        learner.zero_grad(set_to_none=True)
        width = len(lengths)
        inputs = torch.tensor([prompt] * width, device=device)
        mask = torch.arange(len(ids), device=device)[:, None] < torch.tensor(lengths, device=device)
        factors = mask * advantage[start:start + width]
        terms = prefix_replay(learner, inputs, ids.to(device), q.to(device), factors, arm)
        backward_fp32(learner, terms, accumulated)
        del terms
        start += width
    if start != 8 or len(rewards) != 8:
        raise ValueError('Incomplete prompt group')
