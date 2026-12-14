"""Width-two Qwen3 learner for paired SGD and retained full-parameter diagnostics.

Each learner owns its graph storage, through in-place SGD and recovery.
The frozen sampler always runs outside the learner operator contexts.
"""
from contextlib import ExitStack

import torch

from block_replay import loss_terms, teacher_logits
from exact_forward import decode_layout
from triton_projection import projection_shapes
from input_shapes import NORMS, PROJECTIONS, input_shapes
from interfaces import advantages
from objective import backward_fp32
from ordered_attention import ordered_attention
from policy import ATOL
from wide_replay import families, forward_caps


WIDTH = 2
TILE = 128
FORWARD_CAP = 32
ORDERED = ('v_proj', 'k_proj', 'q_proj', 'down_proj', 'gate_proj', 'up_proj', 'o_proj')
EOS = 151645


def plan():
    return dict(width=WIDTH, tile=TILE, forward_cap=FORWARD_CAP, input_vjp_width=4,
                small=dict(cap='all', ordered_weights=list(ORDERED), rounding='carry', pack=1),
                large=dict(cap='linear', decode='down8_mean', graph_norms=True, graph_dx=TILE),
                kv='reverse BF16 Triton', behavior='full FP32 detached q', backward_intervals=8)


def _graphs(model, device):
    from graph_dx import DxGraphs
    from graph_norms import ReductionGraphs, learner_graph_stream
    # Capture on a dedicated stream. Hand the graphs to the stream that runs
    # the learner only after all graph outputs have finished initialization.
    with torch.npu.device(device.index):
        current = torch.npu.current_stream(device.index)
        banks = getattr(model, '_score_graphs', None)
        if banks is None:
            current.synchronize()
            with learner_graph_stream():
                norms = ReductionGraphs(model, tile=TILE)
                dx = DxGraphs(model, TILE)
            norms.stream = dx.stream = current
            banks = model._score_graphs = (norms, dx)
        return banks


def _check_part(tokens, q, vocabulary):
    if (tokens.dtype != torch.long or tokens.ndim != 3 or tokens.shape[1:] != (WIDTH, 1)
            or not 1 <= len(tokens) <= 1024):
        raise ValueError('Expected 1..1024 token positions for the frozen width of two')
    if q is not None and (q.dtype != torch.float32 or q.shape != (len(tokens), WIDTH, vocabulary)):
        raise ValueError('Expected the full FP32 behavior distribution for every position')


def replay(model, prompt, tokens, q, factors, arm, *, trace=False):
    """Return summed per-position losses or (score, logits) pairs with live VJPs."""
    config = model.config
    if config.model_type != 'qwen3' or config.hidden_size not in (1024, 2048):
        raise ValueError('Expected the tested 0.6B or 1.7B Qwen3 layout')
    large = config.hidden_size == 2048
    if arm not in ('A', 'B') or (large and arm == 'B' and not trace):
        raise ValueError('1.7B centered scores are reserved for paired diagnostics')
    _check_part(tokens, q, config.vocab_size)
    if prompt.ndim != 2 or prompt.shape[0] != WIDTH or not 1 <= prompt.shape[1] <= 512:
        raise ValueError('Invalid width-two prompt')
    if arm == 'B' and (q is None or q.device != tokens.device):
        raise ValueError('Centered replay requires paired behavior probabilities on the learner')
    if not trace and (factors is None or factors.shape != tokens.shape[:2] or factors.device != tokens.device
                      or factors.dtype != torch.float32 or factors.requires_grad):
        raise ValueError('Expected one detached FP32 masked advantage per position and lane')
    with ExitStack() as contexts:
        if large:
            contexts.enter_context(decode_layout(model, 'down8_mean'))
        npu = prompt.device.type == 'npu'
        contexts.enter_context(forward_caps(model, families('linear' if large else 'all'), FORWARD_CAP))
        contexts.enter_context(ordered_attention(model, chunk=8, which='triton' if npu else 'both'))
        if large and npu:
            from graph_dx import graph_dx
            from graph_norms import graph_norms
            norms, dx = _graphs(model, prompt.device)
            contexts.enter_context(graph_dx(model, dx))
            contexts.enter_context(graph_norms(model, norms))
        elif large:
            contexts.enter_context(input_shapes(model, projections=PROJECTIONS, norms=NORMS,
                                                 width=4, norm_width=1, per_token_mean=True))
        else:
            from triton_weight import torch_reference, triton_vjp
            reduce = triton_vjp if npu else torch_reference
            contexts.enter_context(projection_shapes(model, order=ORDERED,
                                                       dx_widths=dict.fromkeys(PROJECTIONS, 4), vjp=reduce))
        chunks = teacher_logits(model, prompt, tokens, TILE, align=True)
    return loss_terms(chunks, tokens, q.detach() if arm == 'B' else None, factors, arm,
                      trace=trace, vectorized=arm == 'A')


def _check_group(parts, vocabulary):
    """Check the entire rollout before modifying a caller's accumulated gradients."""
    if len(parts) != 8 // WIDTH:
        raise ValueError('Expected four width-two microbatches')
    for tokens, q, lengths in parts:
        _check_part(tokens, q, vocabulary)
        if (q is None or len(lengths) != WIDTH or any(type(n) is not int or not 1 <= n <= len(tokens)
                                                     for n in lengths) or max(lengths) != len(tokens)):
            raise ValueError('Incomplete group, invalid lengths or excess padding')
        ids = tokens.detach().cpu()[:, :, 0]
        if int(ids.min()) < 0 or int(ids.max()) >= vocabulary:
            raise ValueError('Token outside vocabulary')
        weights = q.detach().cpu()
        for lane, length in enumerate(lengths):
            ids_lane = ids[:length, lane]
            if (ids_lane[:-1] == EOS).any() or (length < 1024 and int(ids_lane[-1]) != EOS):
                raise ValueError('Mask must include the first EOS or reach the 1024-token limit')
            active = weights[:length, lane]
            error = (active.sum(-1, dtype=torch.float64) - 1).abs().max().item()
            if (not 0 <= error <= ATOL or active.min().item() < 0
                    or (active.gather(1, ids_lane[:, None]) <= 0).any()):
                raise ValueError('Invalid behavior probability in an active row')
            if not torch.isfinite(weights[length:, lane]).all():
                raise ValueError('Nonfinite behavior row after EOS')


def accumulate_group(learner, prompt, parts, rewards, arm, accumulated):
    """Accumulate unnormalized gradients. TrialLearner.step applies the global token denominator."""
    device = next(learner.parameters()).device
    advantage = torch.tensor(advantages(rewards), device=device, dtype=torch.float32)
    parts = tuple(parts)
    _check_group(parts, learner.config.vocab_size)
    inputs = torch.tensor([prompt] * WIDTH, device=device, dtype=torch.long)
    for index, (tokens, q, lengths) in enumerate(parts):
        learner.zero_grad(set_to_none=True)
        offset = index * WIDTH
        mask = torch.arange(len(tokens), device=device)[:, None] < torch.tensor(lengths, device=device)
        factors = mask * advantage[offset:offset+WIDTH]
        behavior = q.detach().to(device) if arm == 'B' else None
        terms = replay(learner, inputs, tokens.to(device), behavior, factors, arm)
        backward_fp32(learner, terms, accumulated)
        del terms, behavior
