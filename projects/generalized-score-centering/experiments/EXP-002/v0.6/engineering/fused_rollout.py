"""EOS-aware fusion of four width-two behavior microbatches for EXP-002 v0.6."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Lock
from weakref import WeakKeyDictionary

from fused_behavior import BATCH, PAIRS, WIDTH, FusedDecoder, sample_four, tensor_hash
from policy import ATOL, seed_for, torch
from reward_gate import decode_outcome


class _Session:
    """Per-model ownership of the graph, its static buffers and its NPU stream."""
    def __init__(self):
        self.lock = Lock()
        self.decoder = None
        self.signature = None
        self.stream = None

    @staticmethod
    def parameters(model):
        # Both checkpoint copies and parameter replacements invalidate a graph.
        return tuple((p.device, p.dtype, p.data_ptr(), p._version) for p in model.parameters())

    @contextmanager
    def activate(self, model):
        from weakref import proxy
        with self.lock, torch.no_grad():
            signature = self.parameters(model)
            if signature != self.signature:
                self.decoder = FusedDecoder(proxy(model))
                self.stream = None
                self.signature = signature
            device = signature[0][0]
            try:
                if device.type == 'cpu':
                    yield self.decoder
                else:
                    with torch.npu.device(device.index):
                        torch.npu.synchronize(device.index)
                        if self.stream is None:
                            self.stream = torch.npu.Stream()
                        with torch.npu.stream(self.stream):
                            try:
                                yield self.decoder
                            finally:
                                self.stream.synchronize()
                if self.parameters(model) != signature:
                    raise RuntimeError('Sampler weights changed during a prompt group')
            except BaseException:
                # A failed capture can leave some sections initialized, others eager.
                self.signature = self.decoder = self.stream = None
                raise


_sessions = WeakKeyDictionary()
_creation = Lock()


def _bind(sampler, width):
    if width != WIDTH or sampler.training or sampler.config._attn_implementation != 'eager':
        raise ValueError('Expected the validated width-two eval-mode eager sampler')
    with _creation:
        state = _sessions.get(sampler)
        if state is None:
            state = _Session()
            _sessions[sampler] = state
        return state


def _grade_pair(tokenizer, valid, row, pair):
    """Apply the original reward, EOS and FP32 q checks on a completed CPU pair."""
    ids, q = pair
    if (ids.shape != (len(q), WIDTH, 1) or ids.dtype != torch.long or q.dtype != torch.float32
            or q.ndim != 3 or q.shape[1] != WIDTH or q.requires_grad
            or ids.device.type != 'cpu' or q.device.type != 'cpu' or not 1 <= len(q) <= 1024
            or len(q) % 16):
        raise ValueError('Invalid behavior microbatch')
    outcomes, lengths = [], []
    max_error = 0.
    for lane in range(WIDTH):
        response = ids[:, lane, 0].tolist()
        if tokenizer.eos_token_id in response:
            response = response[:response.index(tokenizer.eos_token_id)+1]
        length = len(response)
        lengths.append(length)
        outcome = decode_outcome(tokenizer, valid, response, row)
        weights = q[:length, lane].contiguous()
        error = (weights.sum(-1, dtype=torch.float64) - 1).abs().max().item()
        if not 0 <= error <= ATOL or weights.min().item() < 0 or (weights.gather(1, ids[:length, lane]) <= 0).any():
            raise ValueError('Invalid multinomial distribution')
        max_error = max(max_error, error)
        outcome['q_sha256'] = tensor_hash(weights)
        outcomes.append(outcome)
    stop = max(lengths)
    if len(q) != ((stop + 15)//16)*16:
        raise ValueError('Incorrect pair EOS termination boundary')
    return outcomes, (ids[:stop], q[:stop], lengths), max_error


def generate(sampler, tokenizer, valid, prompt, row, width, *, seed=2026121102, purpose='reward'):
    """Drop-in graph_sampling.generate with ordered assembly after independent pair stops."""
    session = _bind(sampler, width)
    seeds = [seed_for(seed, purpose, row['semantic_id'], offset) for offset in range(0, BATCH, WIDTH)]
    pending = [None] * PAIRS
    with ThreadPoolExecutor(max_workers=1) as cpu:
        def receive(index, pair):
            if pending[index] is not None:
                raise RuntimeError('Duplicate behavior pair')
            pending[index] = cpu.submit(_grade_pair, tokenizer, valid, row, pair)

        with session.activate(sampler) as decoder:
            inputs = torch.tensor([prompt] * WIDTH, device=next(sampler.parameters()).device)
            sample_four(decoder.model, inputs, seeds, 1024, decoder, eos=tokenizer.eos_token_id, on_pair=receive)
        if any(job is None for job in pending):
            raise RuntimeError('Incomplete behavior group')
        outcomes, parts, maximum = [], [], 0.
        for job in pending:
            pair_outcomes, part, error = job.result()
            outcomes.extend(pair_outcomes)
            parts.append(part)
            maximum = max(maximum, error)
    return outcomes, parts, seeds, maximum
