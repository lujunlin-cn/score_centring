"""Run the checkpoint and Gram pipeline with a tiny, offline Qwen3 on CPU."""
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from checkpoints import Checkpoints, digest, file_hash, read
from learner_state import load_rank, save_rank
from policy_storage import Policy, RANKS_PER_ARM
from model_layout import split_named
from shard_gram import gram_shard, merge_grams

# Import the original objective and group normalization, leaving the old experiment intact.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'EXP-002/v0.6/code'))
from interfaces import advantages
from objective import objective


def _new_model(tied):
    cfg = Qwen3Config(vocab_size=64, num_hidden_layers=2, hidden_size=32,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                      intermediate_size=48, tie_word_embeddings=tied, attention_dropout=0.)
    return Qwen3ForCausalLM(cfg).cpu().float().eval()


def _learners(sampler, ranks):
    import copy
    result = {}
    for arm in ('A', 'B'):
        model = copy.deepcopy(sampler)
        states = [(part, torch.optim.SGD(part.values(), lr=.01, foreach=False))
                  for part in split_named(model, ranks)]
        result[arm] = model, states
    return result


def _draw(sampler, generator, step):
    # Short artificial behavior trajectories, with a fixed mixed reward fixture.
    prefix = torch.full((8, 1), step, dtype=torch.long)
    with torch.no_grad():
        q = sampler(prefix).logits[:, -1, :].softmax(-1)
        ids = torch.multinomial(q, 1, generator=generator)
    rewards = [0, 1, 0, 0, 1, 1, 0, 0]
    trace = dict(step=step, prompt=prefix.tolist(), tokens=ids.tolist(), rewards=rewards,
                 advantages=advantages(rewards), q_sha256=hashlib.sha256(q.numpy().tobytes()).hexdigest())
    return trace, prefix, ids, q


def _update(learners, draw):
    trace, prefix, ids, q = draw
    for arm, (model, states) in learners.items():
        model.zero_grad(set_to_none=True)
        scores = objective(model(prefix).logits[:, -1, :], ids, q, arm)
        loss = -(scores * torch.tensor(trace['advantages'])).sum() / ids.numel()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        for _, optimizer in states:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)


def _measure(model, draw, ranks):
    trace, prefix, ids, q = draw
    logits = model(prefix).logits[:, -1, :]
    rows = []
    for arm in ('B', 'A'):
        for score in objective(logits, ids, q, arm):
            grads = torch.autograd.grad(score, tuple(model.parameters()), retain_graph=True)
            rows.append(torch.cat([g.flatten() for g in grads]).numpy())
    # A dense reference exists only in this tiny CPU correctness test.
    matrix = np.stack(rows)
    partials = []
    start = 0
    for part in split_named(model, ranks):
        end = start + sum(p.numel() for p in part.values())
        blocks = [(start, matrix[:8, start:end], matrix[8:, start:end])]
        partials.append(gram_shard(blocks, start=start, stop=end, group_id=digest(trace), detailed=True))
        start = end
    result = merge_grams(partials, numel=matrix.shape[1])
    cross = np.array(result['cross_gram'])
    joint = np.block([[np.array(result['gram']), cross], [cross.T, np.array(result['raw_gram'])]])
    dense = matrix.astype(np.float64)
    reference = dense @ dense.T
    np.testing.assert_allclose(joint, reference, rtol=1e-12, atol=1e-12)
    return float(np.max(np.abs(joint - reference)))


def rehearse(model):
    from prepare import archive_seed
    torch.set_num_threads(1)
    seed = 41
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    sampler = _new_model(tied=model == '1.7B')
    ranks = RANKS_PER_ARM[model]
    learners = _learners(sampler, ranks)
    count = sum(p.numel() for p in sampler.parameters())
    policy = Policy(model, 'smoke-replay', seed, digest({'fixture': model}), (2, 5), ranks, count, 0)
    with TemporaryDirectory() as work:
        root = Path(work) / 'storage'
        store = Checkpoints(root, policy)
        for step in range(1, 6):
            draw = _draw(sampler, rng, step)
            _update(learners, draw)
            with store.stage(step, dict(step=step, groups=[draw[0]])) as folder:
                for arm, (_, states) in learners.items():
                    for rank, (master, optimizer) in enumerate(states):
                        save_rank(folder, arm, rank, master, optimizer, rng_state=rng.get_state())
            if step == 3:
                # Restore into newly allocated models, advance both paths on the next rollout.
                restored = _learners(sampler, ranks)
                checkpoint = Checkpoints(root, policy).recover()
                replay = torch.Generator()
                for arm, (_, states) in restored.items():
                    for rank, (master, optimizer) in enumerate(states):
                        state = load_rank(checkpoint, arm, rank, master, optimizer)
                        torch.testing.assert_close(state, rng.get_state(), rtol=0, atol=0)
                        replay.set_state(state)
            if step >= 4:
                next_draw = _draw(sampler, replay, step)
                if next_draw[0] != draw[0]:
                    raise ValueError('RNG or trajectory diverged after restore')
                _update(restored, next_draw)
                for arm in learners:
                    for a, b in zip(learners[arm][0].parameters(), restored[arm][0].parameters(), strict=True):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
        error = _measure(learners['A'][0], draw, ranks)
        receipt = archive_seed(root, Path(work) / 'archive', policy)
        store.close_after_archive(receipt, file_hash(receipt))
        if read(store.recover() / 'trace.json')['groups'] != [draw[0]]:
            raise ValueError('Final trace changed')
        return dict(profile=model, device='cpu', fixture='tiny-random-Qwen3', parameters=count,
                    shards_per_arm=ranks, paired_steps=5, restored_step=3, exact_next_steps=2,
                    gram_max_abs_error=error, archived_steps=list(policy.milestones),
                    final_rank_files=len(list(store.steps.rglob('*.pt'))))
