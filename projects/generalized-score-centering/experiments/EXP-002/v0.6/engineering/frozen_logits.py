"""Bounded, seed-local host snapshots of the frozen decoder's actual logits."""
import hashlib

import torch


# 128 width-two microbatches of 1,024 steps at 151,936 BF16 logits fit in 75 GiB.
BUDGET = 80 << 30


def fingerprint(model):
    return tuple((p.device, p.dtype, p.data_ptr(), p._version)
                 for p in (*model.parameters(), *model.buffers()))


def digest(tensor):
    return hashlib.sha256(tensor.view(torch.uint8).numpy()).digest()


class FrozenLogits:
    """One instance per fixed initial model. Publish complete, validated replays only."""
    def __init__(self, initial, *, budget=BUDGET):
        self.initial = initial
        self.signature = fingerprint(initial)
        self.entries = {}
        self.budget = budget
        self.size = 0
        self.hits = self.misses = 0

    def lookup(self, initial, prefix, ids):
        self.check(initial)
        if prefix.dtype != torch.long or ids.dtype != torch.long:
            raise ValueError('Expected int64 replay keys')
        # Both complete lanes, including the masked tail. Their shapes are [2,P] and [T,2,1].
        key = (prefix.cpu().numpy().tobytes(), ids.cpu().numpy().tobytes())
        saved = self.entries.get(key)
        if saved is None:
            self.misses += 1
        else:
            self.hits += 1
        return key, saved

    def check(self, initial):
        if (initial is not self.initial or initial.training or any(p.requires_grad for p in initial.parameters())
                or fingerprint(initial) != self.signature):
            raise RuntimeError('Frozen replay model changed')

    @staticmethod
    def pack(logits):
        # Downcast only when every bit round-trips, including the sign of zeros.
        packed = logits.bfloat16()
        if not torch.equal(packed.float().view(torch.int32), logits.view(torch.int32)):
            packed = logits.clone()
        return packed, digest(packed)

    @staticmethod
    def unpack(block, device):
        packed, witness = block
        if digest(packed) != witness:
            raise RuntimeError('Changed cached logits')
        return packed.float().to(device).unbind()

    def store(self, key, blocks):
        self.check(self.initial)
        size = sum(value.numel() * value.element_size() for value, _ in blocks)
        if self.size + size <= self.budget:
            self.entries[key] = tuple(blocks)
            self.size += size
