"""One coordinator per seed. Use one local paired process or a CPU Gloo group."""
from contextlib import ExitStack

import torch.distributed as dist

from checkpoints import digest, read
from learner_state import load_rank, save_rank


class PairedIO:
    """Commit both learners in one shared directory, with one or two arms per rank.

    Construction, save and restore are collective on the supplied group.
    With split_arms=True, the first policy.ranks Gloo ranks own A and the
    second half own B. For two hosts of four ranks each, pass ranks=4 in
    the policy and a single eight-rank Gloo group ordered by host.
    """

    def __init__(self, store, group=None, *, split_arms=False):
        self.store = store
        self.group = group
        self.rank = 0
        if group is not None:
            if dist.get_backend(group) != 'gloo':
                raise ValueError('Use the host-side Gloo group')
            self.rank = dist.get_rank(group)
        self.size = 1 if group is None else dist.get_world_size(group)
        # Reject a bad per-rank layout on every worker before deriving shard IDs.
        self._local(lambda: ['layout', split_arms, store.policy.ranks], agree=True)
        if type(split_arms) is not bool or self.size != store.policy.ranks * (2 if split_arms else 1):
            raise ValueError('Process count disagrees with the pinned shard layout')
        self.split_arms = split_arms
        self.shard_rank = self.rank % store.policy.ranks
        self.local_arms = ('A', 'B')
        if split_arms:
            self.local_arms = ('A',) if self.rank < store.policy.ranks else ('B',)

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

    def _local(self, action, *, agree=False):
        if self.group is None:
            return action()
        # Keep all tensors local. Every participant receives an error before rank 0
        # can commit, including a mismatch in the seed or the shared behavior trace.
        result = None
        error = None
        identity = None
        try:
            result = action()
            if agree:
                identity = digest(result)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        statuses = [None] * self.size
        dist.all_gather_object(statuses, (identity, error), group=self.group)
        for rank, (key, failure) in enumerate(statuses):
            if failure or key != statuses[0][0]:
                raise RuntimeError(f'Rank {rank}: {failure or "checkpoint identity mismatch"}')
        return result

    def _check(self, operation, arms, step=None, trace=None):
        def identity():
            if self.split_arms and set(arms) != set(self.local_arms):
                raise ValueError(f'Expected only arm {self.local_arms[0]} on this rank')
            return [operation, self.split_arms, str(self.store.root), self.store.policy.identity(), step, trace]

        # Agree before modifying files or loading even an empty run.
        self._local(identity, agree=True)

    def save(self, step, trace, arms, rng_state):
        """Map each local arm to (named FP32 master shard, corresponding SGD)."""
        self._check('save', arms, step, trace)
        with ExitStack() as stack:
            folder = self._leader(lambda: stack.enter_context(self.store.stage(step, trace)))

            def write_shards():
                for arm in self.local_arms:
                    save_rank(folder, arm, self.shard_rank, *arms[arm], rng_state=rng_state)
                return trace

            self._local(write_shards, agree=True)
            self._leader(stack.close)
        return self.store.folder(step)

    def restore(self, arms):
        """On failure discard the new learners. Project BF16 and set RNG only on success."""
        self._check('restore', arms)
        folder = self._leader(self.store.recover)
        if folder is None:
            return None
        step = int(folder.name)
        trace = self._local(lambda: read(folder / 'trace.json'), agree=True)

        def load_shards():
            return {arm: load_rank(folder, arm, self.shard_rank, *arms[arm]) for arm in self.local_arms}

        return dict(step=step, rng_states=self._local(load_shards), trace=trace)
