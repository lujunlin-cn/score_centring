"""Teacher-force a distinct frozen 1.7B model in tiles and retain the original FP64 metrics."""
from contextlib import ExitStack

import torch

from accelerated_learner import FORWARD_CAP, TILE
from block_replay import tiles
from exact_forward import decode_layout
from graph_norms import ReductionGraphs, graph_norms, learner_graph_stream
from ordered_attention import ordered_attention
from wide_replay import families, forward_caps


def frozen_bank(model):
    if model.training or any(p.requires_grad for p in model.parameters()) or model.config.hidden_size != 2048:
        raise ValueError('Expected the frozen Qwen3-1.7B')
    stream = torch.npu.current_stream(next(model.parameters()).device.index)
    stream.synchronize()
    with learner_graph_stream():
        bank = ReductionGraphs(model, tile=TILE)
    bank.stream = stream
    return bank


@torch.no_grad()
def frozen_logits(model, prefix, ids, bank):
    """Preserve the independent initial policy and its exact prefill shape."""
    if (model.training or any(p.requires_grad for p in model.parameters()) or len(prefix) != 2
            or ids.shape[1:] != (2, 1) or next(model.parameters()).device != ids.device):
        raise ValueError('Expected an independent width-two initial policy')
    with ExitStack() as stack:
        stack.enter_context(decode_layout(model, 'down8_mean'))
        stack.enter_context(forward_caps(model, families('linear'), FORWARD_CAP))
        stack.enter_context(ordered_attention(model, chunk=8, which='triton'))
        stack.enter_context(graph_norms(model, bank))
        prefill = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
        values = [prefill.logits[:, -1].float().contiguous()]
        past = prefill.past_key_values
        for start, stop in tiles(len(ids), TILE):
            tokens = ids[start-1:stop-1, :, 0].T.contiguous()
            out = model(input_ids=tokens, past_key_values=past, use_cache=True)
            past = out.past_key_values
            values.extend(out.logits.transpose(0, 1).contiguous().float().unbind())
    if len(values) != len(ids):
        raise ValueError('Incomplete initial policy replay')
    return values


def distributions(bank):
    """Use the independent tiled provider when caching is disabled."""
    import paired_distributions as original
    from probe_paired_step import scoped

    @torch.no_grad()
    def wrapped(initial, model, prefix, ids, q, outputs, sites, shared, **kwargs):
        if kwargs.get('cache') is not None:
            return original.distributions(initial, model, prefix, ids, q, outputs, sites, shared, **kwargs)
        # The initial decoder below switches streams. Finish the graph bank on
        # the bank's own stream and hand immutable logits to the decoder stream.
        produced = frozen_logits(initial, prefix, ids, bank)
        torch.npu.current_stream(ids.device.index).synchronize()

        def host_block(decoder, past, prefix, ids, q, outputs, start, cached=None):
            cached = produced[start:start + original.CHUNK]
            return original._host_block(decoder, past, prefix, ids, q, outputs, start, cached)

        original_fn = original.distributions.__wrapped__
        run = scoped(original_fn, _host_block=host_block)
        run.__kwdefaults__ = original_fn.__kwdefaults__
        return run(initial, model, prefix, ids, q, outputs, sites, shared, **kwargs)

    return wrapped
