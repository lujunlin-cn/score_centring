"""CPU tests for streaming and two-process reduction of full score Grams."""
from dataclasses import replace
from datetime import timedelta
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import shard_gram as sg


def scores():
    cells = np.arange(8 * 37).reshape(8, 37)
    return np.sin(cells ** 2).astype('f4'), np.cos(cells * 0.07).astype('f4')


def shard(start, stop, detailed=True):
    sc, raw = scores()
    blocks = ((i, sc[:, i:min(i + 7, stop)], raw[:, i:min(i + 7, stop)] if detailed else None)
              for i in range(start, stop, 7))
    return sg.gram_shard(blocks, start=start, stop=stop, group_id='trace-1', detailed=detailed)


def two_ranks(rank, store_path):
    import torch.distributed as dist

    store = dist.FileStore(store_path, 2)
    dist.init_process_group('gloo', store=store, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        sc, raw = scores()
        start, stop = ((9, 37), (0, 9))[rank]
        params = dict(start=start, stop=stop, group_id='trace-1', numel=37, detailed=True)
        blocks = [(start, sc[:, start:stop], raw[:, start:stop])]
        answer = sg.distributed_gram(blocks, **params)
        reference = sg.merge_grams([shard(0, 9), shard(9, 37)], numel=37)
        for key in reference:
            np.testing.assert_allclose(answer[key], reference[key], rtol=1e-13, atol=1e-13)
        # A failed producer on one rank must release the peer from the collective.
        with unittest.TestCase().assertRaisesRegex(ValueError, 'rank 1'):
            sg.distributed_gram(blocks if rank == 0 else [], **params)
    finally:
        dist.destroy_process_group()


class ShardGramTests(unittest.TestCase):
    def test_uneven_shards_tail_and_orientation(self):
        sc, raw = (x.astype('f8') for x in scores())
        with patch.object(sg, 'BLOCK', 4):
            ranges = [(0, 3), (3, 16), (16, 37)]
            parts = [shard(a, b) for a, b in ranges]
            result = sg.merge_grams(reversed(parts), numel=37)
            light = sg.merge_grams([shard(a, b, False) for a, b in ranges], numel=37)
        self.assertEqual(result, sg.merge_grams(parts, numel=37))
        self.assertEqual(light['gram'], result['gram'])
        self.assertIsNone(light['raw_gram'])
        self.assertIsNone(light['cross_gram'])
        for key, expected in [('gram', sc @ sc.T), ('raw_gram', raw @ raw.T),
                              ('cross_gram', sc @ raw.T)]:
            np.testing.assert_allclose(result[key], expected, rtol=1e-13, atol=1e-13)

    def test_invalid_block_stream(self):
        sc, raw = scores()
        invalid = sc.copy()
        invalid[0, 0] = np.nan
        cases = [[], [(1, sc, raw)], [(0, sc[:, :25], raw[:, :25])],
                 [(0, sc, raw), (0, sc, raw)], [(0, sc[:7], raw)], [(0, sc, raw[:, :36])],
                 [(0, sc, None)], [(0, invalid, raw)], [(0, sc, invalid)],
                 [(0, sc.astype('f2'), raw)], [(0, sc[:, :0], raw[:, :0])]]
        for i, blocks in enumerate(cases):
            with self.subTest(case=i), self.assertRaises(ValueError):
                sg.gram_shard(blocks, start=0, stop=37, group_id='trace-1', detailed=True)

    def test_invalid_shards(self):
        first, last = shard(0, 7), shard(7, 37)
        cases = [[], [last], [first], [first, first, last], [first, shard(5, 37)],
                 [first, shard(9, 37)], [first, replace(last, identity=b'other')],
                 [first, shard(7, 37, False)], [first, replace(last, matrix=np.eye(7))],
                 [first, replace(last, matrix=np.full((16, 16), np.inf))]]
        for i, parts in enumerate(cases):
            with self.subTest(case=i), self.assertRaises(ValueError):
                sg.merge_grams(parts, numel=37)

    def test_nearly_collinear_and_impossible_cross_inner_product(self):
        sc, raw = scores()
        raw = sc + np.float32(1e-6) * raw
        parts = [sg.gram_shard([(a, sc[:, a:b], raw[:, a:b])], start=a, stop=b,
                               group_id='trace-1', detailed=True) for a, b in [(0, 7), (7, 37)]]
        joint = sg.merge_grams(parts, numel=37)
        np.testing.assert_allclose(joint['cross_gram'], sc.astype('f8') @ raw.astype('f8').T,
                                   rtol=1e-13, atol=1e-13)
        parts[0].matrix[0, 8] = parts[0].matrix[8, 0] = 1e6
        with self.assertRaisesRegex(ValueError, 'joint Gram'):
            sg.merge_grams(parts, numel=37)

    def test_zero_energy_rejected_only_after_complete_reduction(self):
        empty = sg.gram_shard([(0, np.zeros((8, 7)), None)], start=0, stop=7, group_id='trace-1')
        with self.assertRaises(ValueError):
            sg.merge_grams([empty], numel=7)
        self.assertEqual(sg.merge_grams([empty, shard(7, 37, False)], numel=37)['gram'],
                         shard(7, 37, False).matrix.tolist())

    @unittest.skipUnless(find_spec('torch') and find_spec('transformers'), 'EXP-002 dependencies')
    def test_frozen_gram11_reference(self):
        import torch
        base = Path(__file__).resolve().parents[2] / 'EXP-002'
        folders = [str(base / folder) for folder in ('v1.1/code', 'v0.6/code', 'v0.6/engineering')]
        with patch.object(sys, 'path', folders + sys.path):
            import gram11
            from stats11 import check_gram
        full = np.vstack(scores())
        vectors = [[torch.from_numpy(row[:9]), torch.from_numpy(row[9:])] for row in full]
        expected = gram11.gram_matrix(vectors)
        result = sg.merge_grams([shard(0, 9), shard(9, 37)], numel=37)
        cross = np.asarray(result['cross_gram'])
        joint = np.block([[np.asarray(result['gram']), cross], [cross.T, np.asarray(result['raw_gram'])]])
        np.testing.assert_allclose(check_gram(joint, 16), expected, rtol=1e-13, atol=1e-13)

    @unittest.skipUnless(find_spec('torch'), 'CPU PyTorch with Gloo')
    def test_two_ranks(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp
        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest('CPU Gloo required')
        with tempfile.TemporaryDirectory() as folder:
            mp.spawn(two_ranks, args=(str(Path(folder) / 'rendezvous'),), nprocs=2)


if __name__ == '__main__':
    unittest.main()
