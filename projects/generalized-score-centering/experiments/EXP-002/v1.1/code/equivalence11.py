"""Independent short-prefix VJPs and forced-token checks for real engineering probes."""
import math

import torch

import accelerated_learner
from gradient_gate import inspect
from gram11 import _sampler_rows, _tiles
from objective import backward_fp32, prefix_reference
from policy import ATOL, incremental, probabilities


def _tied(model):
    table = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    named = list(model.named_parameters())
    slots = [i for i, (_, value) in enumerate(named) if value.data_ptr() == table.data_ptr()]
    if (head is not table or len(slots) != 1 or named[slots[0]][0] != 'model.embed_tokens.weight'
            or len(named) != 310 or sum(t.numel() for _, t in named) != 596049920):
        raise ValueError('Unexpected tied Qwen3-0.6B parameter indexing')
    return dict(index=slots[0], key=named[slots[0]][0], shape=list(table.shape))


@torch.no_grad()
def _forced(initial, prefix, trace, parts):
    """Force actual paired tokens through an independent eager initial-policy KV path."""
    total = 0
    peak = 0.
    for index, (tokens, center, lengths) in enumerate(parts):
        outcomes = trace['outcomes'][2*index:2*index+2]
        rows = _sampler_rows(center, lengths, trace['normalization'][index], outcomes)
        ids = tokens.to(prefix.device)
        history = None
        for lane, length in enumerate(lengths):
            if tokens[:length, lane, 0].tolist() != outcomes[lane]['tokens']:
                raise ValueError('Changed behavior trajectory')
        for start in range(0, len(tokens), 16):
            stop = min(start + 16, len(tokens))
            predictions = []
            for t in range(start, stop):
                logits, history = incremental(initial, prefix if t == 0 else ids[t-1], history)
                predictions.append(probabilities(logits))
            active = torch.arange(start, stop)[:, None] < torch.tensor(lengths)
            eager = torch.stack(predictions).cpu()[active]
            source = rows[start:stop][active]
            delta = (eager - source).abs().max().item()
            if not delta <= ATOL:
                raise ValueError(f'VeRL vs eager initial distribution mismatch {delta}')
            peak = max(peak, delta)
            total += len(eager)
    if total != trace['valid_tokens']:
        raise ValueError('Partial probability replay')
    return dict(tokens=total, max_abs=peak)


def _short(learner, prompt, ids, q, lane, arm):
    # Both replay functions return a loss. A single negative unit factor selects
    # the positive score VJP of just the requested response in a width-two graph.
    scale = torch.zeros(ids.shape[:2], device=ids.device)
    scale[:, lane] = -1.
    candidate, reference = {}, {}
    accelerated = accelerated_learner.replay(learner, prompt, ids, q, scale, arm)
    backward_fp32(learner, accelerated, candidate)
    del accelerated
    independent = prefix_reference(learner, prompt, ids, q, scale, arm, monolithic=False)
    backward_fp32(learner, independent, reference)
    report = inspect(learner, candidate, reference)
    if not 0 <= report['rel_l2'] <= 0.015625:
        raise ValueError(f'Independent prefix mismatch {arm} {lane} {len(ids)} {report["rel_l2"]}')
    report.pop('data')
    report.pop('columns')
    report.update(lane=lane, arm=arm, length=len(ids))
    return report, [value.cpu() for value in candidate.values()], [value.cpu() for value in reference.values()]


def _difference(a, b, ref_a, ref_b):
    # A-B can vanish at initialization. Use the larger arm norm for scale.
    totals = torch.zeros(5, dtype=torch.float64)
    for block in _tiles([a, b, ref_a, ref_b]):
        x, y, r, s = block.double()
        delta, expected = x-y, r-s
        for i, vector in enumerate((x, y, delta, expected, delta-expected)):
            totals[i] += torch.dot(vector, vector)
    na, nb, actual, expected, error = totals.sqrt().tolist()
    if not all(math.isfinite(z) for z in (na, nb, actual, expected, error)) or max(na, nb) <= 0:
        raise ValueError('Invalid short A-B comparison')
    return dict(arm_delta_l2=actual, reference_delta_l2=expected, difference_norm=error,
                difference_relative_to_larger_arm=error / max(na, nb))


def _shift(a, b, rewards):
    # Each of the two responses uses the other one's reward as its U baseline.
    left, right = rewards
    maximum = 0.
    for block in _tiles([a, b]):
        x, y = block.double()
        u = ((left-right)*x + (right-left)*y) / 2
        moved = ((left-right-1)*x + (right-left-1)*y) / 2
        peak = (moved - u + (x+y)/2).abs().max().item()
        if not peak <= 1e-12:
            raise ValueError(f'Baseline shift identity failed {peak}')
        maximum = max(peak, maximum)
    return maximum


def verify_pair(learner, initial, trace, parts):
    """One real eight-response probe, with a short two-lane independent reference."""
    tied = _tied(learner)
    if _tied(initial) != tied or initial is learner or any(p.requires_grad for p in initial.parameters()):
        raise ValueError('Require a separate frozen initial model')
    accelerated_learner._check_group(parts, learner.config.vocab_size)
    device = next(learner.parameters()).device
    prefix = torch.tensor([trace['prompt']] * 2, device=device)
    result = dict(tied=tied, replay=_forced(initial, prefix, trace, parts), short=[], arm_delta=[], shift=[])
    pair = next((i for i, (_, _, lengths) in enumerate(parts) if min(lengths) >= 8), None)
    if pair is None:
        raise ValueError('Need two complete 8-token prefixes for the engineering reference')
    result['pair'] = pair
    tokens, q, _ = parts[pair]
    rewards = trace['rewards'][2*pair:2*pair+2]
    for length in (3, 8):
        scores = {'A': [], 'B': []}
        for lane in range(2):
            reference = {}
            for arm in ('A', 'B'):
                report, actual, reference[arm] = _short(learner, prefix, tokens[:length].to(device),
                                                        q[:length].to(device), lane, arm)
                result['short'].append(report)
                scores[arm].append(actual)
            result['arm_delta'].append(dict(length=length, lane=lane,
                **_difference(scores['A'][lane], scores['B'][lane], reference['A'], reference['B'])))
            del reference
        for arm in ('A', 'B'):
            result['shift'].append(dict(arm=arm, length=length, max_error=_shift(*scores[arm], rewards)))
    return result
