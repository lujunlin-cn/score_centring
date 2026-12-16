"""Check four real 1.7B microbatches against an independent per-token eager model."""
from concurrent.futures import ThreadPoolExecutor
import sys
from time import perf_counter

from probe import NAME, ROOT, initialize, sample_group, smoke


def main(folder):
    import torch
    from accelerated_learner import _check_group
    from equivalence11 import _forced
    from fast_learner import prepare_buckets, release_buckets, replay
    from frozen_blocks import frozen_bank, frozen_logits
    from policy import ATOL, load, probabilities
    from runtime11 import digest, publish, read, release_sampler

    inputs = smoke()
    trace, parts = sample_group(inputs)
    if trace != read(ROOT/'baseline01/trace.json'):
        raise RuntimeError('Changed behavior')
    release_sampler(inputs[3])
    del inputs
    initial = load(NAME, 0, learner=False)
    learner = load(NAME, 1, learner=True)
    independent = load(NAME, 1, learner=False)
    _check_group(parts, learner.config.vocab_size)
    prepare_buckets(learner)
    bank = frozen_bank(independent)
    prompt = torch.tensor([trace['prompt']] * 2)
    rows = []

    def force():
        torch.npu.set_device(0)
        start = perf_counter()
        result = _forced(initial, prompt.to('npu:0'), trace, parts)
        result['seconds'] = perf_counter() - start
        publish(folder/'forced.json', result)
        return result

    with ThreadPoolExecutor(1) as executor:
        eager = executor.submit(force)
        prefix = prompt.to('npu:1')
        for index, (tokens, weights, lengths) in enumerate(parts):
            ids = tokens.to('npu:1')
            q = weights.to('npu:1')
            torch.npu.synchronize()
            start = perf_counter()
            prediction = replay(learner, prefix, ids, q, None, 'B', trace=True, tail=True, vector_b=True)
            torch.npu.synchronize()
            learner_s = perf_counter() - start
            start = perf_counter()
            reference = frozen_logits(independent, prefix, ids, bank)
            torch.npu.synchronize()
            frozen_s = perf_counter() - start
            seen = 0
            maximum = 0.
            with torch.no_grad():
                for begin in range(0, len(tokens), 16):
                    end = min(begin+16, len(tokens))
                    z = torch.stack([x[1].detach() for x in prediction[begin:end]])
                    z0 = torch.stack(reference[begin:end])
                    if not torch.equal(z, z0):
                        raise ValueError('Different independent frozen logits')
                    active = torch.arange(begin, end)[:, None] < torch.tensor(lengths)
                    dist = torch.stack([probabilities(x) for x in z]).cpu()
                    delta = (dist[active] - weights.raw_rows[begin:end][active]).abs().max().item()
                    if not delta <= ATOL:
                        publish(folder/'mismatch.json', dict(index=index, begin=begin, error=delta))
                        raise ValueError(f'Learner versus sampler drift {delta}')
                    maximum = max(delta, maximum)
                    seen += int(active.sum())
            record = dict(index=index, lengths=lengths, tokens=seen, learner_s=learner_s,
                          frozen_s=frozen_s, max_abs=maximum)
            rows.append(record)
            publish(folder/f'part_{index}.json', record)
            print('CHECK', record, flush=True)
            del prediction, reference, z, z0, q
        forced = eager.result()
    if sum(r['tokens'] for r in rows) != forced['tokens'] or forced['tokens'] != trace['valid_tokens']:
        raise RuntimeError('Partial comparison')
    release_buckets(learner)
    for graph in bank.graphs.values():
        graph.graph.reset()
    publish(folder/'done.json', dict(parts=rows, forced=forced, trace=digest(trace), tolerance=ATOL))
    print('VERIFIED', forced, flush=True)


if __name__ == '__main__':
    out = ROOT/sys.argv[1]
    initialize(out)
    main(out)
