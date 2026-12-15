"""One coordinator per seed. Use one local paired process or a CPU Gloo group."""
from contextlib import ExitStack

import torch.distributed as dist

from checkpoints import digest, read
from learner_state import load_rank, save_rank


class PairedIO:
    """Each process owns disjoint FP32 parameter shards for both learners."""

    def __init__(self, store, group=None):
        self.store = store
        self.group = group
        self.rank = 0
        if group is not None:
            if dist.get_backend(group) != 'gloo':
                raise ValueError('Use the host-side Gloo group')
            self.rank = dist.get_rank(group)
        size = 1 if group is None else dist.get_world_size(group)
        if size != store.policy.ranks:
            raise ValueError('Process count disagrees with the pinned shard layout')

    def _leader(self, action):
        if self.group is None:
            return action()
        message = [None, None]
        if self.rank == 0:
            try:
                message[0] = action()
            except Exception as exc:
                message[1] = f'{type(exc).__name__}: {exc}'
        dist.broadcast_object_list(message, src=dist.get_global_rank(self.group, 0), group=self.group)
        if message[1]:
            raise RuntimeError(message[1])
        return message[0]

    def _local(self, action, step, trace):
        if self.group is None:
            return action()
        # Keep all tensors local. Every participant receives an error before rank 0
        # can commit, including a mismatch in the seed or the shared behavior trace.
        result = None
        error = None
        identity = None
        try:
            identity = digest([self.store.policy.identity(), step, trace])
            result = action()
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        statuses = [None] * self.store.policy.ranks
        dist.all_gather_object(statuses, (identity, error), group=self.group)
        for rank, (key, failure) in enumerate(statuses):
            if failure or key != statuses[0][0]:
                raise RuntimeError(f'Rank {rank}: {failure or "checkpoint identity mismatch"}')
        return result

    def save(self, step, trace, arms, rng_state):
        """arms maps A and B to (named local FP32 master, corresponding SGD)."""
        with ExitStack() as stack:
            folder = self._leader(lambda: stack.enter_context(self.store.stage(step, trace)))

            def write_pair():
                for arm in ('A', 'B'):
                    save_rank(folder, arm, self.rank, *arms[arm], rng_state=rng_state)

            self._local(write_pair, step, trace)
            self._leader(stack.close)
        return self.store.folder(step)

    def restore(self, arms):
        """On failure discard the new learners. Project BF16 and set RNG only on success."""
        folder = self._leader(self.store.recover)
        if folder is None:
            return None
        step = int(folder.name)

        def load_pair():
            return {arm: load_rank(folder, arm, self.rank, *arms[arm]) for arm in ('A', 'B')}

        states = self._local(load_pair, step, None)
        return dict(step=step, rng_states=states, trace=read(folder / 'trace.json'))
