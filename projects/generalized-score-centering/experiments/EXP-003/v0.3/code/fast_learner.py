"""Opt-in width-two Qwen3-1.7B replay. Baseline imports are from the pinned release."""
from contextlib import ExitStack

import torch

from accelerated_learner import _check_part, _graphs, FORWARD_CAP, TILE
from block_replay import loss_terms, teacher_logits
from exact_forward import decode_layout
from graph_dx import graph_dx
from graph_norms import graph_norms
from ordered_attention import ordered_attention
from wide_replay import families, forward_caps


def prepare_buckets(model):
    """Capture a bounded set of fixed-width banks before the shared sampler starts."""
    from graph_dx import DxGraphs
    from graph_norms import ReductionGraphs, learner_graph_stream

    if model.training or model.config.hidden_size != 2048:
        raise ValueError('Expected the verified 1.7B shape')
    device = next(model.parameters()).device
    with torch.npu.device(device.index):
        stream = torch.npu.current_stream(device.index)
        banks = {128: _graphs(model, device)}
        stream.synchronize()
        with learner_graph_stream():
            for width in (32, 64):
                norms = ReductionGraphs(model, tile=width)
                dx = DxGraphs(model, width)
                norms.stream = dx.stream = stream
                banks[width] = norms, dx
        model._score_buckets = banks


def release_buckets(model):
    banks = getattr(model, '_score_buckets', None)
    if banks is None:
        return
    with torch.npu.device(next(model.parameters()).device.index):
        torch.npu.synchronize()
        for norms, dx in banks.values():
            for compiled in norms.graphs.values():
                compiled.graph.reset()
            for _, compiled in dx.graphs.values():
                compiled.graph.reset()
            norms.graphs.clear()
            dx.graphs.clear()
        del model._score_buckets, model._score_graphs


class RowBank:
    """Batch the independent 128-element Q/K rows. Preserve original hidden reduction."""
    def __init__(self, bank):
        self.bank = bank

    def reduce(self, values, *, mean):
        if not mean and values.ndim == 4 and values.shape[-1] == 128:
            return values.sum(-1, keepdim=True)
        return self.bank.reduce(values, mean=mean)


class InputBank:
    def __init__(self, bank, *, head=True, tail=False):
        self.original = bank
        self.model, self.graphs, self.families = bank.model, bank.graphs, bank.families
        self.head = head
        self.tail = tail

    def check_stream(self):
        self.original.check_stream()

    def apply(self, layer, incoming, weight):
        self.check_stream()
        if (weight.data_ptr() != self.graphs[layer][0] or weight.data_ptr() != layer.weight.data_ptr()
                or weight.device != self.original.device or not weight.is_contiguous()
                or weight.dtype != torch.bfloat16 or incoming.device != weight.device
                or incoming.dtype != weight.dtype or incoming.ndim != 3 or incoming.shape[0] != 2
                or incoming.shape[2] != layer.out_features or not 1 <= incoming.shape[1] <= self.original.tile):
            raise ValueError('Stale graph or invalid input adjoint')
        if self.head and layer is self.model.lm_head and incoming.shape[1] > 4:
            # Keep the vocabulary as the reduction dimension. All leading rows are independent.
            rows = incoming.transpose(0, 1).contiguous()
            dx = torch.mm(rows.flatten(0, 1), weight)
            return dx.view(len(rows), 2, -1).transpose(0, 1).contiguous()
        if self.tail and 16 <= incoming.shape[1] < self.original.tile:
            size = incoming.shape[1]
            end = size - size % 4
            _, compiled = self.graphs[layer]
            compiled.inputs[0][:, :end].copy_(incoming[:, :end])
            compiled.graph.replay()
            main = compiled.outputs[:, :end]
            if end == size:
                return main.clone()
            suffix = self.original.apply(layer, incoming[:, end:], weight)
            return torch.cat([main, suffix], 1)
        return self.original.apply(layer, incoming, weight)


def replay(model, prompt, tokens, q, factors, arm, *, trace=False, head=True,
           tail=False, vector_b=False, batch_qk=True):
    if model.config.hidden_size != 2048 or model.config.model_type != 'qwen3' or model.training:
        raise ValueError('Only the 1.7B Qwen3 learner has been characterized')
    if prompt.ndim != 2 or prompt.shape[0] != 2 or not 1 <= prompt.shape[1] <= 512:
        raise ValueError('Expected width two and a nonempty prompt of at most 512 tokens')
    _check_part(tokens, q, model.config.vocab_size)
    if arm == 'B' and (q is None or q.device != tokens.device or q.requires_grad):
        raise ValueError('Missing detached center or device mismatch')
    if not trace and (factors.shape != tokens.shape[:2] or factors.requires_grad or
                      factors.dtype != torch.float32 or factors.device != tokens.device):
        raise ValueError('Expected one detached FP32 weight per token')
    if hasattr(model, '_score_buckets'):
        # Eight equal intervals have at most ceil(length/8) positions each.
        width = next(w for w in (32, 64, 128) if len(tokens) <= 8*w)
        norms, dx = model._score_buckets[width]
    else:
        norms, dx = _graphs(model, prompt.device)
    with ExitStack() as stack:
        stack.enter_context(decode_layout(model, 'down8_mean'))
        stack.enter_context(forward_caps(model, families('linear'), FORWARD_CAP))
        stack.enter_context(ordered_attention(model, chunk=8, which='triton'))
        stack.enter_context(graph_dx(model, InputBank(dx, head=head, tail=tail)))
        stack.enter_context(graph_norms(model, RowBank(norms) if batch_qk else norms))
        chunks = teacher_logits(model, prompt, tokens, TILE, align=True)
    return loss_terms(chunks, tokens, q if arm == 'B' else None, factors, arm,
                      trace=trace, vectorized=arm == 'A' or vector_b)
