"""CPU transport, failure and exact-order checks against the frozen serial VJP."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import torch
import ordered_reduction as ordered
from objective import backward_fp32, time_intervals


def replay(model, prompt, ids, q, factors, arm):
    # Every term references its full earlier history. This stresses retain_graph,
    # including the final nonuniform segment and an EOS-masked lane.
    state = prompt.to(torch.bfloat16)
    terms = []
    for i in range(len(ids)):
        state = model(state + ids[i].to(torch.bfloat16)/16).tanh()
        scores = state.float()
        if arm == 'B':
            scores = scores - (scores * q[i].detach()).sum(-1, keepdim=True)
        terms.append(-(scores[:, 0] * factors[i]).sum())
    return tuple(terms)


class TransportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = torch.nn.Linear(3, 3, dtype=torch.bfloat16)
        with torch.no_grad():
            self.model.weight.copy_(torch.arange(9).reshape(3,3)/10)
            self.model.bias.fill_(.125)
        self.job = ordered.Microbatch('step-and-weights', 'A', 0, 0, 1)
        self.enterContext(patch('kv_replay.prefix_replay', replay))

    def inputs(self, job):
        ids = torch.arange(job.length*2).view(-1, 2, 1) % 7
        factors = torch.tensor([[.75, -1.25]]*job.length)
        factors[job.length//2:, 1] = 0
        q = torch.full((job.length, 2, 3), 1/3)
        return self.model, torch.arange(6).reshape(2, 3), ids, q, factors, job.arm

    def segments(self, job):
        return ordered.segment_vjps(*self.inputs(job))

    def mock(self, constant):
        return {key: torch.full_like(p, constant) for key, p in self.model.named_parameters()}

    def publish(self, job, segments):
        return ordered.publish_microbatch(self.root, job, segments, max_host_bytes=12)

    def test_exact_vjp_order_both_arms(self):
        for arm in ('A', 'B'):
            jobs = [replace(self.job, arm=arm, group=g, offset=i, length=n)
                    for g,i,n in [(0,0,1),(0,2,8),(0,4,11),(0,6,6),(3,0,2)]]
            expected = {}
            for job in jobs:
                backward_fp32(self.model, replay(*self.inputs(job)), expected)
            receipts = {job: self.publish(job, self.segments(job)) for job in reversed(jobs)}
            reducer = ordered.OrderedReducer(self.model, jobs, max_host_bytes=10)
            for job in jobs:
                receipt = reducer.consume(self.root, job, expected_sha256=receipts[job])
                self.assertEqual(receipt, receipts[job])
                self.assertEqual(len(list(job.path(self.root).glob('*.bf16'))), len(time_intervals(job.length)))
            actual = reducer.finish()
            self.assertEqual(actual.keys(),expected.keys())
            for key, value in expected.items():
                self.assertEqual(actual[key].dtype, torch.float32)
                self.assertTrue(torch.equal(actual[key].view(torch.int32), value.view(torch.int32)))
            self.assertTrue(all(p.grad is None for p in self.model.parameters()))
            with self.assertRaises(RuntimeError):
                reducer.finish()

    def test_local_and_remote_segments_interleave(self):
        jobs = [replace(self.job,offset=i,length=9) for i in (0,2,4,6)]
        reducer = ordered.OrderedReducer(self.model,jobs,max_host_bytes=16)
        expected = {}
        for i, job in enumerate(jobs):
            backward_fp32(self.model,replay(*self.inputs(job)),expected)
            if i%2:
                sha = self.publish(job,self.segments(job))
                reducer.consume(self.root,job,expected_sha256=sha)
            else:
                reducer.consume_local(job,self.segments(job))
        for name, grad in reducer.finish().items():
            self.assertTrue(torch.equal(grad.view(torch.int32),expected[name].view(torch.int32)))
        rejected = ordered.OrderedReducer(self.model,[jobs[0]],max_host_bytes=16)
        with self.assertRaises(ValueError):
            rejected.consume_local(jobs[0],[(0,self.mock(1))])
        with self.assertRaises(RuntimeError):
            rejected.finish()

    def test_group_microbatch_and_segment_order(self):
        # FP32 (2**25 + 1) - 2**25 loses the unit, while early cancellation preserves it.
        job = replace(self.job, length=3)
        self.publish(job, [(i, self.mock(value)) for i,value in enumerate([2**25, 1, -2**25])])
        later = replace(self.job, group=1)
        self.publish(later, [(0, self.mock(1))])
        reducer = ordered.OrderedReducer(self.model, [job, later], max_host_bytes=8)
        with self.assertRaises(ValueError):
            reducer.consume(self.root, later)
        reducer.consume(self.root,job)
        with self.assertRaises(ValueError):
            reducer.consume(self.root,job)
        with self.assertRaises(RuntimeError):
            reducer.finish()
        reducer.consume(self.root,later)
        for tensor in reducer.finish().values():
            self.assertTrue((tensor == 1).all())
        for invalid in ([later,job], [job,job], [job,replace(later,arm='B')]):
            with self.assertRaises(ValueError):
                ordered.OrderedReducer(self.model,invalid,max_host_bytes=8)
        self.assertEqual(ordered.OrderedReducer(self.model,[],max_host_bytes=8).finish(), {})

    def test_double_buffer_bytes_and_bits(self):
        chunks = []
        main = threading.get_ident()
        write = ordered._write
        def observe(stream, digest, chunk):
            chunks.append((chunk.data_ptr(),chunk.numel()*chunk.element_size(),threading.get_ident()))
            write(stream, digest, chunk)
        data = self.mock(-0.0)
        data['weight'][0,0] = torch.finfo(torch.bfloat16).tiny
        with patch.object(ordered, '_write', observe):
            self.publish(self.job, [(0, data)])
        self.assertEqual(len(set(row[0] for row in chunks)), 2)
        self.assertTrue(all(size <= 6 and thread != main for _,size,thread in chunks))
        raw = (self.job.path(self.root)/'0.bf16').read_bytes()
        self.assertEqual(raw, b''.join(x.view(torch.uint8).numpy().tobytes() for x in data.values()))
        descriptor = json.loads((self.job.path(self.root)/'0.json').read_bytes())
        self.assertEqual(hashlib.sha256(raw).hexdigest(),descriptor['sha256'])
        reducer = ordered.OrderedReducer(self.model,[self.job],max_host_bytes=4)
        reducer.consume(self.root,self.job)
        for key, value in reducer.finish().items():
            self.assertTrue(torch.equal(value.view(torch.int32), data[key].float().view(torch.int32)))

    def test_corruption_prevents_partial_accumulation(self):
        job = replace(self.job,length=2)
        self.publish(job, self.segments(job))
        folder = job.path(self.root)
        for filename in ('1.bf16', '0.json', '0.bf16'):
            path = folder/filename
            raw = path.read_bytes()
            if filename == '1.bf16':
                path.write_bytes(raw[:-1])
            elif filename == '0.json':
                path.write_bytes(raw+b' ')
            else:
                path.write_bytes(bytes([raw[0]^1])+raw[1:])
            reducer = ordered.OrderedReducer(self.model,[job],max_host_bytes=16)
            with self.assertRaises(ValueError):
                reducer.consume(self.root,job)
            with self.assertRaises(RuntimeError):
                reducer.finish()
            path.write_bytes(raw)
            with self.assertRaises(ValueError):
                reducer.consume(self.root,job)
        clean = ordered.OrderedReducer(self.model,[job],max_host_bytes=16)
        clean.consume(self.root,job)
        self.assertTrue(clean.finish())

    def test_receipt_and_different_identity(self):
        self.publish(self.job,self.segments(self.job))
        reducer = ordered.OrderedReducer(self.model,[self.job],max_host_bytes=4)
        with self.assertRaises(ValueError):
            reducer.consume(self.root,self.job,expected_sha256='0'*64)
        path = self.job.path(self.root)/'ready.json'
        info = json.loads(path.read_bytes())
        info['job']['identity'] = 'other-weights'
        path.write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError, 'Wrong job'):
            reducer.consume(self.root,self.job)
        with self.assertRaises(FileExistsError):
            self.publish(self.job,self.segments(self.job))

    def test_faults_never_commit(self):
        failures = [[], [(1,self.mock(1))], [(0,self.mock(1)),(1,self.mock(2))],
                    [(0,self.mock(float('nan')))], [(0,self.mock(float('inf')))],
                    [(0,{'bad':torch.ones(1)})]]
        for i, stream in enumerate(failures):
            job = replace(self.job,group=i)
            with self.assertRaises(ValueError):
                self.publish(job,stream)
            self.assertFalse((job.path(self.root)/'ready.json').exists())
        job = replace(self.job, group=6)
        with patch.object(ordered, '_write', side_effect=OSError('disk full')), self.assertRaises(OSError):
            self.publish(job,self.segments(job))
        self.assertFalse((job.path(self.root)/'ready.json').exists())
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_interrupted_producer_and_duplicate_owner(self):
        job = replace(self.job, length=2)
        first = threading.Event()
        release = threading.Event()
        def produce():
            yield 0, self.mock(1)
            first.set()
            if not release.wait(10):
                raise TimeoutError('consumer did not release test writer')
            yield 1, self.mock(2)
        reducer = ordered.OrderedReducer(self.model,[job],max_host_bytes=8)
        with ThreadPoolExecutor(max_workers=1) as pool:
            published = pool.submit(self.publish,job,produce())
            try:
                self.assertTrue(first.wait(10))
                self.assertTrue((job.path(self.root)/'0.json').exists())
                with self.assertRaises(FileNotFoundError):
                    reducer.consume(self.root,job)
                with self.assertRaises(FileExistsError):
                    self.publish(job,[])
            finally:
                release.set()
            reducer.consume(self.root,job,expected_sha256=published.result())
        self.assertTrue(all((g == 3).all() for g in reducer.finish().values()))

    def test_accumulator_overflow_and_wrong_layout(self):
        job = replace(self.job, length=2)
        self.publish(job,[(0,self.mock(3e38)),(1,self.mock(3e38))])
        reducer = ordered.OrderedReducer(self.model,[job],max_host_bytes=8)
        reducer.consume(self.root,job)
        with self.assertRaisesRegex(ValueError,'Nonfinite FP32'):
            reducer.finish()
        model = torch.nn.Linear(4, 3, dtype=torch.bfloat16)
        reducer = ordered.OrderedReducer(model,[job],max_host_bytes=8)
        with self.assertRaises(ValueError):
            reducer.consume(self.root, job)


if __name__ == '__main__':
    unittest.main()
