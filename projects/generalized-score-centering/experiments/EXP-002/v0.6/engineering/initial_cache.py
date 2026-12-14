"""Per-process cache of the frozen initial model's last hidden states.

Only the initial-policy argument of the reviewed distributions() is adapted.
The current learner and its independent incremental replay retain their own
state, and KL still receives the original head logits. All hit logits must
match the cold logits byte for byte on the complete width-two prefix.
"""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import hashlib
from types import SimpleNamespace

import torch

from fast_diagnostics import reference_distributions
from graph_sampling import _bind


def _fingerprint(model):
    return tuple((v.device, v.dtype, v.data_ptr(), v._version)
                 for v in (*model.parameters(), *model.buffers()))


def _add(digest, values):
    digest.update(memoryview(values.detach().cpu().contiguous().view(torch.uint8).numpy()).cast('B'))


class HiddenModel(torch.nn.Module):
    """Frozen graph sections return the pre-LM-head representation in their logits slot."""
    def __init__(self, initial):
        super().__init__()
        self.config = initial.config
        self.model = initial.model
        self.lm_head = torch.nn.Identity()
        self.eval()

    def forward(self, *, input_ids, past_key_values, use_cache, logits_to_keep):
        if past_key_values is not None or not use_cache or logits_to_keep != 1:
            raise ValueError('Expected the original frozen prefill')
        result = self.model(input_ids=input_ids, past_key_values=None, use_cache=True)
        return SimpleNamespace(logits=result.last_hidden_state[:, -1:, :],
                               past_key_values=result.past_key_values)


@dataclass(frozen=True)
class Entry:
    hidden: torch.Tensor
    digest: str


class InitialCache:
    """One frozen model and one case on one device. No shared mutable state across arms."""
    def __init__(self, initial):
        if initial.training or any(p.requires_grad or p.dtype != torch.bfloat16 for p in initial.parameters()):
            raise ValueError('Expected eval-mode BF16 initial weights without gradients')
        self.initial = initial
        self.fingerprint = _fingerprint(initial)
        self.trunk = HiddenModel(initial)
        self.entries = {}
        self.hits = 0
        self.misses = 0

    @property
    def size_bytes(self):
        return sum(e.hidden.numel()*e.hidden.element_size() for e in self.entries.values())

    @torch.no_grad()
    def distributions(self, initial, model, prefix, ids, q, outputs, sites, shared):
        if initial is not self.initial or initial.training or _fingerprint(initial) != self.fingerprint:
            raise RuntimeError('Initial weights or buffers changed')
        if (prefix.ndim != 2 or prefix.shape[0] != 2 or ids.shape[1:] != (2, 1)
                or not 1 <= len(ids) <= 1024 or prefix.dtype != torch.long or ids.dtype != torch.long):
            raise ValueError('Expected width-two int64 prompt and response')
        key = hashlib.sha256(str((tuple(prefix.shape), tuple(ids.shape))).encode('ascii'))
        _add(key, prefix)
        _add(key, ids)
        key = key.hexdigest()
        previous = self.entries.get(key)
        service = _bind(self.trunk, 2).activate() if previous is None else nullcontext(None)
        digest = hashlib.sha256()
        hidden = []
        pending = []
        position = 0
        replay = previous.hidden.to(ids.device) if previous is not None else None
        with service as decoder:
            def lookup(**kwargs):
                nonlocal position
                if position >= len(ids):
                    raise RuntimeError('Extra initial-policy invocation')
                if decoder is None:
                    last = replay[position]
                    history = position+1
                else:
                    result = decoder(**kwargs)
                    last = result.logits[:, -1:, :].to(torch.bfloat16, copy=True)
                    history = result.past_key_values
                    # A captured section overwrites its static output on the next call.
                    hidden.append(last)
                logits = initial.lm_head(last)
                if logits.dtype != torch.bfloat16:
                    raise ValueError('Expected raw BF16 output-head logits')
                pending.append(logits)
                position += 1
                if len(pending) == 16 or position == len(ids):
                    _add(digest, torch.stack(pending))
                    pending.clear()
                return SimpleNamespace(logits=logits, past_key_values=history)

            values = reference_distributions(lookup, model, prefix, ids, q, outputs, sites, shared)
        if position != len(ids) or _fingerprint(initial) != self.fingerprint:
            raise RuntimeError('Incomplete replay or initial weights changed during replay')
        if previous is None:
            self.entries[key] = Entry(torch.stack(hidden).cpu(), digest.hexdigest())
            self.misses += 1
        else:
            if digest.hexdigest() != previous.digest:
                raise RuntimeError('Reconstructed frozen logits changed')
            self.hits += 1
        return values


@contextmanager
def cached_initial(initial):
    """Place inside parallel_diagnostics.kernels(), spanning all local checkpoints."""
    from unittest.mock import patch
    import diagnostics
    cache = InitialCache(initial)
    with patch.object(diagnostics, 'distributions', cache.distributions):
        yield cache
