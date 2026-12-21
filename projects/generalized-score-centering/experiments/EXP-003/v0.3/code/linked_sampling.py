"""Isolated sampler experiments. All attention operands have the original active length.

linked   reuse graph-backed residual/cos/sin, with an ordinary dynamic KV history
slots    additionally append only one K/V timestep to a time-major allocation
stream   additionally overlap chunked host copies and pair grading
copy     linked graph inputs and chunked host copies with the original dynamic KV
verl     copy path using veRL's pinned, nonblocking offload primitive
"""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

import torch

from fused_behavior import BATCH, PAIRS, WIDTH, build_sections, sample_four
from fused_rollout import _bind, _grade_pair
from policy import probabilities, sample, seed_for

MODES = ('linked', 'slots', 'stream', 'copy', 'verl')
CHUNK = 16


class LinkedSection:
    """Only context is dynamic. Earlier captured graphs own the other three buffers."""
    def __init__(self, function, inputs):
        context, *fixed = inputs
        self.context = context.clone()
        self.fixed = tuple(fixed)
        self.pointers = tuple(x.data_ptr() for x in self.fixed)
        for _ in range(3):
            function(self.context, *self.fixed)
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, stream=torch.npu.current_stream()):
            self.outputs = function(self.context, *self.fixed)

    def __call__(self, context, *fixed):
        if any(a is not b for a, b in zip(fixed, self.fixed, strict=True)):
            raise RuntimeError('Unexpected upstream graph output replacement')
        if self.context.shape != context.shape or self.context.dtype != context.dtype:
            raise RuntimeError('Unexpected attention output shape or dtype')
        self.context.copy_(context)
        self.graph.replay()
        return self.outputs

    def verify(self):
        if self.pointers != tuple(x.data_ptr() for x in self.fixed):
            raise RuntimeError('Graph-backed residual or rotary storage was replaced')


class PrefixSlots:
    """Store [time, 2, batch, kv_heads, head_dim] per layer and expose HF views."""
    def __init__(self, history, capacity):
        batch, heads, length, dim = history[0][0].shape
        if batch != BATCH or capacity < length:
            raise ValueError('Unexpected prefill shape or capacity')
        self.length = length
        self.layers = []
        for key, value in history:
            if key.shape != (batch, heads, length, dim) or key.shape != value.shape:
                raise ValueError('Inconsistent KV prefill shape')
            cache = key.new_empty((capacity, 2, batch, heads, dim))
            torch.stack((key.permute(2, 0, 1, 3), value.permute(2, 0, 1, 3)), 1, out=cache[:length])
            self.layers.append(cache)

    def append(self, index, key, value):
        cache = self.layers[index]
        if self.length >= len(cache) or key.shape[-2] != 1 or value.shape != key.shape:
            raise RuntimeError('Expected one live timestep within the KV capacity')
        torch.stack((key.squeeze(-2), value.squeeze(-2)), out=cache[self.length])
        prefix = cache[:self.length+1].permute(1, 2, 3, 0, 4)
        return prefix[0], prefix[1]


class LinkedDecoder:
    """Use the same width-eight sections and unmodified Transformers eager attention."""
    def __init__(self, model, *, slots, length, capture=None):
        from parallel_sampling import Captured
        from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward
        self.model = model
        self.slots = slots
        self.length = length
        self.sections = list(build_sections(model))
        self.attention = tuple(layer.self_attn for layer in model.model.layers)
        self.forward = eager_attention_forward
        self.capture = capture or Captured
        self.linked = capture or LinkedSection
        self.ready = False

    def __call__(self, token, position, history):
        if not self.ready:
            self.sections[0] = self.capture(self.sections[0], (token, position))
        cos, sin, *outputs = self.sections[0](token, position)
        if self.slots and not isinstance(history, PrefixSlots):
            history = PrefixSlots(history, history[0][0].shape[-2]+self.length-1)
        size = history.length if self.slots else history[0][0].shape[-2]
        mask = cos.new_zeros((BATCH, 1, 1, size+1))
        updated = history if self.slots else []
        for index, attn in enumerate(self.attention):
            residual, query, key, value = outputs
            if self.slots:
                key, value = history.append(index, key, value)
            else:
                old_key, old_value = history[index]
                key = torch.cat((old_key, key), dim=-2)
                value = torch.cat((old_value, value), dim=-2)
                updated.append((key, value))
            context, _ = self.forward(attn, query, key, value, mask, scaling=attn.scaling, dropout=0.0)
            inputs = context, residual, cos, sin
            if not self.ready:
                self.sections[index+1] = self.linked(self.sections[index+1], inputs)
            outputs = self.sections[index+1](*inputs)
        if self.slots:
            history.length += 1
        self.ready = True
        return outputs, updated

    def verify(self):
        for section in self.sections[1:]:
            if isinstance(section, LinkedSection):
                section.verify()


class HostCopies:
    """Chunked D2H with a bounded set of live NPU source tensors and pinned destinations."""
    def __init__(self, device, *, use_verl=False):
        self.device = device
        self.offload = None
        if use_verl and device.type == 'npu':
            from verl.utils.activation_offload import SynchronizedGroupOffloadHandler
            self.offload = SynchronizedGroupOffloadHandler.offload
        self.stream = torch.npu.Stream() if device.type == 'npu' else None
        self.blocks = [[] for _ in range(PAIRS)]
        self.next = [0]*PAIRS
        self.transferred = 0
        self.chunks = 0
        self.wait_s = 0.
        self.pending = []

    def send(self, pair, tokens, weights):
        count = len(tokens)
        if count != len(weights) or not 1 <= count <= 1024:
            raise ValueError('Invalid transfer chunk')
        # Transfer each timestep directly. This avoids a full-vocabulary NPU stack
        # allocation while preserving row order and exact q values.
        if self.stream is None:
            for token, qrow in zip(tokens, weights, strict=True):
                ids = token.unsqueeze(0)
                q = qrow.unsqueeze(0)
                self.blocks[pair].append((ids, q))
                self.transferred += q.numel()*q.element_size()+ids.numel()*ids.element_size()
        else:
            self.stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(self.stream):
                for token, qrow in zip(tokens, weights, strict=True):
                    ids = token.unsqueeze(0)
                    q = qrow.unsqueeze(0)
                    self.pending.append((ids, q))
                    if self.offload is not None:
                        host = tuple(self.offload(t, pin_memory=True)[1] for t in (ids, q))
                    else:
                        host = tuple(torch.empty_like(t, device='cpu', pin_memory=True) for t in (ids, q))
                        host[0].copy_(ids, non_blocking=True)
                        host[1].copy_(q, non_blocking=True)
                    self.blocks[pair].append(host)
                    self.transferred += q.numel()*q.element_size()+ids.numel()*ids.element_size()
        tokens.clear()
        weights.clear()
        self.next[pair] += count
        self.chunks += 1

    def drain(self):
        if self.pending:
            begin = monotonic()
            self.stream.synchronize()
            self.wait_s += monotonic()-begin
            self.pending.clear()

    def finish(self, pair):
        self.drain()
        blocks = self.blocks[pair]
        ids, q = zip(*blocks, strict=True)
        results = torch.cat(ids), torch.cat(q)
        blocks.clear()
        if len(results[0]) != self.next[pair]:
            raise RuntimeError('Missing host token block')
        return results


def stream_four(model, prompt, seeds, length, decoder, *, eos, on_pair, statistics, use_verl=False):
    """Keep four original prefills and RNGs. Flush CPU copies at EOS or every 64 positions."""
    if (prompt.ndim != 2 or len(prompt) != WIDTH or not 1 <= length <= 1024 or len(set(seeds)) != PAIRS
            or len(seeds) != PAIRS or decoder.model is not model or model.training):
        raise ValueError('Expected four independent width-two draws')
    generators = [torch.Generator(device=prompt.device).manual_seed(seed) for seed in seeds]
    tokens, weights = [[] for _ in seeds], [[] for _ in seeds]
    histories = []
    transfers = HostCopies(prompt.device, use_verl=use_verl)
    if use_verl:
        statistics['verl_offload'] = transfers.offload is not None
    for i, rng in enumerate(generators):
        ids, q, past = sample(model, prompt, None, rng)
        tokens[i].append(ids)
        weights[i].append(q)
        histories.append([(item[0], item[1]) for item in past])
    history = []
    for entries in zip(*histories, strict=True):
        keys, values = zip(*entries, strict=True)
        history.append((torch.cat(keys), torch.cat(values)))
    del histories, past
    token = torch.cat([rows[0] for rows in tokens])
    positions = torch.arange(prompt.shape[1], prompt.shape[1]+length-1, device=prompt.device)
    done = token[:, 0].eq(eos)
    active = [True]*PAIRS
    results = [None]*PAIRS
    try:
        for step in range(1, length):
            logits, history = decoder(token, positions[step-1:step].view(1, 1), history)
            next_rows = []
            for pair, values in enumerate(logits.split(WIDTH, dim=0)):
                if active[pair]:
                    q = probabilities(values.contiguous())
                    ids = torch.multinomial(q, num_samples=1, generator=generators[pair])
                    tokens[pair].append(ids)
                    weights[pair].append(q)
                    next_rows.append(ids)
                else:
                    next_rows.append(token[pair*WIDTH:(pair+1)*WIDTH])
            token = torch.cat(next_rows)
            done |= token[:, 0].eq(eos)
            if (step+1) % 16:
                continue
            completed = done.reshape(PAIRS, WIDTH).all(-1).cpu().tolist()
            if (step+1) % CHUNK == 0:
                transfers.drain()
            for pair, ended in enumerate(completed):
                if not active[pair]:
                    continue
                if ended or len(tokens[pair]) >= CHUNK:
                    transfers.send(pair, tokens[pair], weights[pair])
                    transfers.drain()
                if ended:
                    active[pair] = False
                    results[pair] = transfers.finish(pair)
                    on_pair(pair, results[pair])
            if not any(active):
                break
        for pair in range(PAIRS):
            if results[pair] is not None:
                continue
            if tokens[pair]:
                transfers.send(pair, tokens[pair], weights[pair])
            results[pair] = transfers.finish(pair)
            on_pair(pair, results[pair])
    finally:
        transfers.drain()
    statistics.update(chunks=transfers.chunks, d2h_bytes=transfers.transferred, transfer_wait_s=transfers.wait_s)
    return results


def generate(sampler, tokenizer, valid, prompt, row, width, *, seed=2026121102, purpose='training',
             mode='linked', statistics=None):
    """Use one per-model stream and cache whose lifetime follows the existing weight signature."""
    if mode not in MODES:
        raise ValueError('Unexpected optimization variant')
    statistics = {} if statistics is None else statistics
    session = _bind(sampler, width)
    seeds = [seed_for(seed, purpose, row['semantic_id'], offset) for offset in range(0, BATCH, WIDTH)]
    pending = [None]*PAIRS
    with ThreadPoolExecutor(max_workers=1) as cpu:
        def receive(index, pair):
            if pending[index] is not None:
                raise RuntimeError('Repeated completed pair')
            pending[index] = cpu.submit(_grade_pair, tokenizer, valid, row, pair)

        with session.activate(sampler) as base:
            inputs = torch.tensor([prompt]*WIDTH, device=next(sampler.parameters()).device)
            if not hasattr(base, 'experiments'):
                base.experiments = {}
            slots = mode in ('slots', 'stream')
            if slots not in base.experiments:
                capture = (lambda fn, args: fn) if inputs.device.type == 'cpu' else None
                base.experiments[slots] = LinkedDecoder(base.model, slots=slots, length=1024, capture=capture)
            decoder = base.experiments[slots]
            statistics['capture'] = not decoder.ready
            started = monotonic()
            if mode in ('stream', 'copy', 'verl'):
                stream_four(base.model, inputs, seeds, 1024, decoder, eos=tokenizer.eos_token_id,
                            on_pair=receive, statistics=statistics, use_verl=mode == 'verl')
            else:
                sample_four(base.model, inputs, seeds, 1024, decoder, eos=tokenizer.eos_token_id, on_pair=receive)
            decoder.verify()
            statistics['decode_and_stage_s'] = monotonic()-started
        start = monotonic()
        outcomes, parts, maximum = [], [], 0.
        for future in pending:
            if future is None:
                raise RuntimeError('Missing behavior pair')
            rows, part, error = future.result()
            outcomes.extend(rows)
            parts.append(part)
            maximum = max(maximum, error)
        statistics['grading_tail_s'] = monotonic()-start
    return outcomes, parts, seeds, maximum
