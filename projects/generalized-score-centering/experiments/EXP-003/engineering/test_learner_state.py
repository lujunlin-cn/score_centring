"""Windows CPU tests for rank-local SGD save and restore."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from learner_state import layout_rank, load_rank, save_rank


def sgd(master, lr=0.01, **kwargs):
    return torch.optim.SGD(master.values(), lr=lr, foreach=False, **kwargs)


def update(model, optimizers, generator):
    x = torch.randn((7, 4), generator=generator)
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    loss = model(x).square().mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    for optimizer in optimizers:
        optimizer.step()
    return loss.item()


class RankStateTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.binding = self.path / 'binding.json'
        self.binding.write_text(json.dumps('a' * 64))
        self.rng = torch.Generator().get_state()
        self.master = dict(torch.nn.Linear(4, 2).named_parameters())
        self.optimizer = sgd(self.master)

    def test_two_shards_resume_exactly(self):
        def learners():
            model = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.Tanh(), torch.nn.Linear(6, 2))
            pieces = [dict(model[i].named_parameters(prefix=str(i))) for i in (0, 2)]
            return model, pieces, [sgd(piece) for piece in pieces]

        generator = torch.Generator().manual_seed(47)
        reference, pieces, opts = learners()
        update(reference, opts, generator)
        for rank, master in enumerate(pieces):
            count = save_rank(self.path, 'B', rank, master, opts[rank],
                              rng_state={'sampler': generator.get_state()})
            self.assertEqual(count, sum(p.numel() for p in master.values()))
            layout = layout_rank(self.path / f'B_{rank:03d}.pt', 'B', rank)
            self.assertEqual(list(layout.items()), [(k, tuple(p.shape)) for k, p in master.items()])
        loss = update(reference, opts, generator)
        resumed, restored, new_opts = learners()
        replay = torch.Generator()
        for rank, master in enumerate(restored):
            before = [id(p) for p in master.values()]
            rng = load_rank(self.path, 'B', rank, master, new_opts[rank])
            self.assertEqual(before, [id(p) for p in master.values()])
            replay.set_state(rng['sampler'])
        self.assertEqual(loss, update(resumed, new_opts, replay))
        self.assertTrue(torch.equal(generator.get_state(), replay.get_state()))
        for expected, actual in zip(reference.parameters(), resumed.parameters(), strict=True):
            self.assertTrue(torch.equal(expected, actual))

    def test_compact_shared_flat_buffer(self):
        buffer = torch.arange(1024 * 1024, dtype=torch.float32)
        master = {'left': torch.nn.Parameter(buffer[:8].view(2, 4).t()),
                  'right': torch.nn.Parameter(buffer[100:117])}
        optimizer = sgd(master)
        self.assertEqual(save_rank(self.path, 'A', 0, master, optimizer, rng_state=self.rng), 25)
        self.assertLess((self.path / 'A_000.pt').stat().st_size, 16384)
        buffer.zero_()
        self.assertTrue(torch.equal(load_rank(self.path, 'A', 0, master, optimizer), self.rng))
        self.assertTrue(torch.equal(buffer[:8], torch.arange(8)))
        self.assertTrue(torch.equal(buffer[100:117], torch.arange(100, 117)))
        self.assertEqual(buffer[200].item(), 0)

    def test_partial_write_and_retry(self):
        with patch('learner_state.os.fsync', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                save_rank(self.path, 'A', 0, self.master, self.optimizer, rng_state=self.rng)
        self.assertEqual(list(self.path.iterdir()), [self.binding])
        save_rank(self.path, 'A', 0, self.master, self.optimizer, rng_state=self.rng)
        path = self.path / 'A_000.pt'
        original = path.read_bytes()
        with self.assertRaises(FileExistsError):
            save_rank(self.path, 'A', 0, self.master, self.optimizer, rng_state=self.rng)
        self.assertEqual(original, path.read_bytes())
        self.assertEqual(set(self.path.iterdir()), {self.binding, path})

    def test_reject_foreign_step_before_copy(self):
        save_rank(self.path, 'A', 0, self.master, self.optimizer, rng_state=self.rng)
        other = self.path / 'other_step'
        other.mkdir()
        (other / 'binding.json').write_text(json.dumps('b' * 64))
        shard = other / 'A_000.pt'
        shard.write_bytes((self.path / 'A_000.pt').read_bytes())
        with self.assertRaisesRegex(ValueError, 'identity'):
            layout_rank(shard, 'A', 0)
        target = dict(torch.nn.Linear(4, 2).named_parameters())
        before = target['weight'].clone()
        with self.assertRaisesRegex(ValueError, 'identity'):
            load_rank(other, 'A', 0, target, sgd(target))
        self.assertTrue(torch.equal(before, target['weight']))

    def test_require_valid_binding_on_read_and_write(self):
        save_rank(self.path, 'A', 0, self.master, self.optimizer, rng_state=self.rng)
        self.binding.unlink()
        for value in [None, '1' * 63, 'A' * 64, 'g' * 64, {}, 3, '']:
            with self.subTest(value=value):
                if value is not None:
                    self.binding.write_text(json.dumps(value))
                with self.assertRaisesRegex(ValueError, 'binding'):
                    save_rank(self.path, 'B', 0, self.master, self.optimizer, rng_state=self.rng)
                with self.assertRaisesRegex(ValueError, 'binding'):
                    layout_rank(self.path / 'A_000.pt', 'A', 0)
                with self.assertRaisesRegex(ValueError, 'binding'):
                    load_rank(self.path, 'A', 0, self.master, self.optimizer)

    def test_reject_empty_rng_on_read_and_write(self):
        save_rank(self.path, 'A', 0, self.master, self.optimizer, rng_state=self.rng)
        shard = self.path / 'A_000.pt'
        payload = torch.load(shard, weights_only=True)
        for rng in [None, {}, {'generator': None}, [], (), '', torch.empty(0, dtype=torch.uint8)]:
            with self.subTest(rng=rng):
                with self.assertRaisesRegex(ValueError, 'RNG'):
                    save_rank(self.path, 'B', 0, self.master, self.optimizer, rng_state=rng)
                payload['rng_state'] = rng
                torch.save(payload, shard)
                with self.assertRaisesRegex(ValueError, 'RNG'):
                    layout_rank(shard, 'A', 0)
                with self.assertRaisesRegex(ValueError, 'RNG'):
                    load_rank(self.path, 'A', 0, self.master, self.optimizer)

    def test_reject_bad_targets_before_copy(self):
        save_rank(self.path, 'A', 0, self.master, self.optimizer, rng_state=self.rng)
        for target in (dict(reversed(list(self.master.items()))),
                       {**self.master, 'bias': torch.nn.Parameter(torch.zeros(3))},
                       {**self.master, 'bias': torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))}):
            with self.assertRaises(ValueError):
                load_rank(self.path, 'A', 0, target, sgd(target))
        with self.assertRaisesRegex(ValueError, 'SGD configuration'):
            load_rank(self.path, 'A', 0, self.master, sgd(self.master, lr=0.02))
        for arm, rank in [('A', 1), ('B', 0), ('../A', 0), ('A', -1)]:
            with self.assertRaises(ValueError):
                layout_rank(self.path / 'A_000.pt', arm, rank)

    def test_reject_invalid_payload(self):
        save_rank(self.path, 'A', 0, self.master, self.optimizer, rng_state=self.rng)
        path = self.path / 'A_000.pt'
        payload = torch.load(path, weights_only=True)
        payload['master']['bias'][0] = float('inf')
        torch.save(payload, path)
        target = dict(torch.nn.Linear(4, 2).named_parameters())
        before = target['weight'].clone()
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            load_rank(self.path, 'A', 0, target, sgd(target))
        self.assertTrue(torch.equal(before, target['weight']))
        payload['numel'] += 1
        torch.save(payload, path)
        with self.assertRaisesRegex(ValueError, 'count'):
            layout_rank(path, 'A', 0)

    def test_reject_bad_shards_and_optimizer(self):
        for optimizer in (sgd(self.master, momentum=0.1), sgd(self.master, weight_decay=0.001),
                          torch.optim.SGD(reversed(list(self.master.values())), lr=0.01)):
            with self.assertRaises(ValueError):
                save_rank(self.path, 'A', 0, self.master, optimizer, rng_state=self.rng)
        other = torch.nn.Parameter(self.master['weight'][0])
        overlapping = {**self.master, 'other': other}
        with self.assertRaisesRegex(ValueError, 'Overlapping'):
            save_rank(self.path, 'A', 0, overlapping, sgd(overlapping), rng_state=self.rng)
        with torch.no_grad():
            self.master['bias'][0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            save_rank(self.path, 'A', 0, self.master, self.optimizer, rng_state=self.rng)
        self.assertEqual(list(self.path.iterdir()), [self.binding])


if __name__ == '__main__':
    unittest.main()
