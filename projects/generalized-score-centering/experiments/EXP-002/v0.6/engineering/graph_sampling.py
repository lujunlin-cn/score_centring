"""Width-two sampling with per-model capture, retaining the frozen reward gate logic.

Import generate or sample_microbatch here in place of the reward_gate entry of
the same name. No global sampler hooks are installed. Sampling, RNG, termination,
grading, group assembly and CPU transfer are performed by the original functions.
"""
from contextlib import contextmanager
from threading import Lock
from types import SimpleNamespace
from weakref import WeakKeyDictionary, proxy

from parallel_sampling import Decoder, WIDTH
from policy import torch
from reward_gate import generate as _generate, sample_microbatch as _sample_microbatch


class _IncrementalModel:
    """Adapt Decoder to the one-step model call in policy.incremental."""
    def __init__(self, model, device):
        self.model = proxy(model)
        self.device = device
        self.decoder = Decoder(self.model)
        self.lock = Lock()
        self.stream = None
        self.positions = None

    def parameters(self):
        return self.model.parameters()

    def __call__(self, *, input_ids, past_key_values, use_cache, logits_to_keep):
        if input_ids.shape[0] != WIDTH or not use_cache or logits_to_keep != 1:
            raise ValueError('Unexpected incremental sampler request')
        if past_key_values is None:
            result = self.model(input_ids=input_ids, past_key_values=None, use_cache=True, logits_to_keep=1)
            history = [(layer[0], layer[1]) for layer in result.past_key_values]
            return SimpleNamespace(logits=result.logits, past_key_values=history)
        offset = past_key_values[0][0].shape[-2]
        position = self.positions[offset:offset+1].view(1, 1)
        logits, history = self.decoder(input_ids, position, past_key_values)
        return SimpleNamespace(logits=logits[:, None, :], past_key_values=history)

    @contextmanager
    def activate(self):
        # One caller owns this decoder's static buffers until all device work is complete.
        with self.lock, torch.no_grad():
            if self.device.type == 'cpu':
                self.positions = torch.arange(512 + 1024)
                yield self
                return
            with torch.npu.device(self.device.index):
                # A sampler loaded or updated on another thread must be visible before capture.
                torch.npu.synchronize(self.device.index)
                if self.stream is None:
                    self.stream = torch.npu.Stream()
                with torch.npu.stream(self.stream):
                    try:
                        if self.positions is None:
                            self.positions = torch.arange(512 + 1024, device=self.device)
                        yield self
                    finally:
                        self.stream.synchronize()


_sessions = WeakKeyDictionary()
_creation = Lock()


def _bind(sampler, width):
    if width != WIDTH:
        raise ValueError('Expected the validated width of two')
    if sampler.training or sampler.config._attn_implementation != 'eager':
        raise ValueError('Expected eval-mode eager model')
    # Graphs capture parameter addresses. A replacement or migration requires a fresh capture.
    pointers = tuple((p.device, p.dtype, p.data_ptr()) for p in sampler.parameters())
    with _creation:
        state = _sessions.get(sampler)
        if state is None or state.pointers != pointers:
            state = _IncrementalModel(sampler, pointers[0][0])
            state.pointers = pointers
            _sessions[sampler] = state
        return state


def sample_microbatch(sampler, prompt, width, seed, eos):
    with _bind(sampler, width).activate() as model:
        return _sample_microbatch(model, prompt, width, seed, eos)


def generate(sampler, tokenizer, valid, prompt, row, width, *, seed=2026121102, purpose='reward'):
    with _bind(sampler, width).activate() as model:
        return _generate(model, tokenizer, valid, prompt, row, width, seed=seed, purpose=purpose)
