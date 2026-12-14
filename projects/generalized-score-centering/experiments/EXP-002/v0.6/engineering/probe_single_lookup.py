"""Isolate one FP32 checkpoint mismatch on the original 0.6B B author_smoke step.

Run in a fresh one-NPU process per shard. Sampler execution finishes before
any strict-determinism control. The controls only replay the isolated lookup
VJP, with the exact same BF16 input, IDs and upstream gradient. No SGD here.
"""
import argparse
import os
from pathlib import Path
import sys

import torch

from probe_paired_step import MODEL, SEEDS, now, schedule, smoke_inputs
from probe_tied_segments import TiedEdges, deterministic_state, restore_determinism
from probe_dx_difference import digest
from single_training import archived_match, resolve_reference


ROW, COLUMN = 481, 666
SHARDS = ((3, 2), (7, 0), (4, 5), (6, 1))


class RowEdges(TiedEdges):
    def __init__(self, model):
        super().__init__(model, [ROW])
        self.ids = {}

    def observe(self, module, args, output):
        if module is self.embed:
            name = f"lookup_{self.sequence['lookup']}"
            self.ids[name] = args[0].detach().clone()
        super().observe(module, args, output)


def repeats(embed, ids, upstream, strict, count):
    """Replay the native EmbeddingBackward without replacing any model gradient."""
    state = deterministic_state()
    try:
        torch.use_deterministic_algorithms(strict, warn_only=False)
        output = torch.nn.functional.embedding(ids, embed.weight, padding_idx=embed.padding_idx)
        values = []
        for i in range(count):
            gradient, = torch.autograd.grad(output, embed.weight, upstream, retain_graph=i+1 < count)
            values.append(gradient[ROW].detach().clone())
            del gradient
        rows = torch.stack(values).cpu()
        return dict(values=rows[:, COLUMN].tolist(), bitwise_variants=len({digest(row) for row in rows}),
                    row_sha256=[digest(row) for row in rows])
    finally:
        restore_determinism(state)


def observe_pair(model, prompt, part, rewards, pair):
    import accelerated_learner as learner
    from objective import time_intervals
    tokens, q, lengths = part
    device = next(model.parameters()).device
    mask = torch.arange(len(tokens), device=device)[:, None] < torch.tensor(lengths, device=device)
    advantage = torch.tensor(learner.advantages(rewards)[2*pair:2*pair+2], dtype=torch.float32, device=device)
    inputs = torch.tensor([prompt]*2, device=device)
    edges = RowEdges(model)
    segments = []
    with edges.installed():
        terms = learner.replay(model, inputs, tokens.to(device), q.detach().to(device), mask*advantage, 'B')
        ids_cpu = {key: ids.cpu() for key, ids in edges.ids.items()}
        for start, stop in time_intervals(len(terms)):
            model.zero_grad(set_to_none=True)
            torch.stack(terms[start:stop]).sum().backward(retain_graph=stop < len(terms))
            data = edges.take(edges.embed.weight.grad.detach())
            observed = {}
            probes = {}
            for name, value in data.items():
                if not name.startswith(('head_', 'lookup_')):
                    continue
                observed[name] = value[0, COLUMN].item()
                if name not in ids_cpu or int((ids_cpu[name] == ROW).sum()) < 2:
                    continue
                ids = edges.ids[name]
                dy = data['upstream_'+name]
                upstream = dy.to(device)
                probes[name] = dict(count=int((ids_cpu[name] == ROW).sum()), ids_sha256=digest(ids_cpu[name].reshape(-1).contiguous()),
                                    upstream_sha256=digest(dy), inputs=dy[..., COLUMN][ids_cpu[name] == ROW].tolist(),
                                    original_sha256=digest(value[0]),
                                    native=repeats(edges.embed, ids, upstream, False, 12),
                                    strict=repeats(edges.embed, ids, upstream, True, 3))
            segments.append(dict(start=start, stop=stop, edge_values=observed, probes=probes,
                                 actual=data['tied'][0, COLUMN].item(), rebuilt=data['edge_order_sum'][0, COLUMN].item()))
    model.zero_grad(set_to_none=True)
    return dict(pair=pair, lengths=lengths, segments=segments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--shard', type=int, required=True, choices=range(len(SHARDS)))
    args = parser.parse_args()
    from build_data import CORPUS, record, sha
    from policy import DATA, load
    from training import read
    from transformers import AutoTokenizer
    import paired_training
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    reference = resolve_reference(args.reference.resolve(), MODEL, SEEDS[0])
    os.chdir(CORPUS)
    question, prompt, inputs = smoke_inputs(DATA)
    plan = schedule(SEEDS[0], [question])
    if read(reference/'schedule.json') != plan or deterministic_state()[0]:
        raise RuntimeError('Wrong engineering input or unexpected global deterministic mode')
    tokenizer = AutoTokenizer.from_pretrained(read(DATA/'weights.json')[MODEL]['path'], local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    sampler = load(MODEL, 0, learner=False)
    learner = load(MODEL, 0, learner=True)
    if torch.npu.device_count() != 1 or os.environ['ASCEND_RT_VISIBLE_DEVICES'] != str(args.shard):
        raise RuntimeError('Wrong four-card sharding')
    record(output/'input.json', dict(engineering_only=True, arm='B', model=MODEL, seed=SEEDS[0], command=sys.argv,
            started=now(), inputs=inputs, sha256=sha(Path(__file__)), groups=SHARDS[args.shard], row=ROW, column=COLUMN,
            initial=learner.model.embed_tokens.weight[ROW, COLUMN].detach().float().item()))
    for pos in SHARDS[args.shard]:
        config = dict(seed=plan[pos]['engineering_seed'], width=2, model=MODEL)
        trace, parts, hashes = paired_training.draw(sampler, tokenizer, valid, question, prompt, config, pos)
        archived_match(reference, pos, trace, hashes)
        result = [observe_pair(learner, prompt, part, trace['rewards'], i) for i, part in enumerate(parts)]
        record(output/f'group_{pos:03d}.json', dict(position=pos, q_sha256=trace['q_sha256'], hashes=hashes,
                tokens=trace['valid_tokens'], pairs=result, finished=now()))
        del parts
        print('LOOKUP_GROUP', pos, now(), flush=True)
    record(output/'summary.json', dict(engineering_only=True, shard=args.shard, groups=SHARDS[args.shard],
                                       finished=now(), files={p.name: sha(p) for p in sorted(output.glob('*.json'))}))


if __name__ == '__main__':
    main()
