"""CPU wire tests. Executing this script also checks the actual pinned JAX loss."""
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT.parent / "v1.3" / "code")]

import c23
from packet_codec import decode_packet
import wires14 as w


KEY = c23.derive_key(semantic_id="toy", seed=2026121401, phase="smoke", group=0)


def toy_rows(n=19):
    rng = np.random.default_rng(330)
    q = rng.uniform(0.1, 1., (n, 43))
    q[::3, :3] *= 50
    q[1] = 1.
    q[2, 6:] = 0.5
    q /= q.sum(axis=1, keepdims=True)
    return q.astype(np.float32)


class WireTests(unittest.TestCase):
    def test_reference_draws_and_independent_decoding(self):
        q = toy_rows()
        positions = np.arange(len(q), dtype=np.int64)[::-1] + 700
        timing = {}
        wire, audit = w.encode_block(q, positions, KEY, timing=timing)
        self.assertEqual(audit, json.loads(json.dumps(audit, allow_nan=False)))
        self.assertEqual(audit, w.verify_block(wire, q, positions, KEY))
        self.assertTrue(all(t >= 0 for t in timing.values()))
        self.assertIn("conditional_s", timing)
        self.assertEqual({name: len(p) for name, p in wire.items()},
                         {name: width * len(q) for name, width in w.WIRE_BYTES.items()})
        self.assertNotEqual(wire["MC6.0"], wire["MC6.1"])
        expected_stream = hashlib.sha256()
        for i, (raw, pos) in enumerate(zip(q, positions, strict=True)):
            for replica in (0, 1):
                for domain, draws in (("winners", 6), ("conditional", 23)):
                    rng = c23._rng(KEY, replica, int(pos), domain)
                    expected_stream.update(rng.random(draws).astype("<f8"))
                ref = c23.make_row(raw, key=KEY, replica=replica, position=int(pos))
                span = slice(12*i, 12*(i+1))
                self.assertEqual(wire[f"MC6.{replica}"][span], ref["plain"])
                self.assertEqual(wire[f"C23.{replica}"][span], ref["packet"])
                single = struct.unpack("<id", wire[f"Ptail.{replica}"][span])
                self.assertEqual(single, (ref["first"], ref["first_mass"]))
        self.assertEqual(audit["aux_sha256"], expected_stream.hexdigest())
        actions = np.arange(len(q))
        for label in ("MC6.0", "MC6.1", "C23.0", "C23.1"):
            conditional = label.startswith("C23")
            actual = w.histogram_scores(actions, wire[label], vocab=43, conditional=conditional)
            expected = np.eye(43)[actions]
            copies = 23 if conditional else 0
            for i in range(len(q)):
                ids, counts, summed = decode_packet(wire[label][12*i:12*(i+1)], vocab=43,
                                                    copies=copies)
                expected[i, list(ids)] -= (np.array(counts) + summed) / (6 * (copies+1))
            np.testing.assert_array_equal(actual, expected.astype(np.float32))

    def test_partition_invariance_and_top32_ties(self):
        q = toy_rows()
        pos = np.arange(len(q))
        full, _ = w.encode_block(q, pos, KEY)
        order = np.random.default_rng(45).permutation(pos)
        parts = [w.encode_block(q[ix], ix, KEY)[0] for ix in np.array_split(order, 3)]
        for label, width in w.WIRE_BYTES.items():
            shuffled = np.frombuffer(b"".join(block[label] for block in parts),
                                     dtype=np.uint8).reshape(len(q), width)
            self.assertEqual(full[label], shuffled[np.argsort(order)].tobytes())
        head = np.frombuffer(full["TOP32.0"], dtype=[("id", "<i4"), ("log", "<f4")])
        head = head.reshape(len(q), 32)
        ids = np.argsort(-q, axis=1, kind="stable")[:, :32]
        truth = q / q.sum(axis=1, dtype=np.float64, keepdims=True)
        np.testing.assert_array_equal(head["id"], ids)
        np.testing.assert_array_equal(head["log"],
                                      np.log(np.take_along_axis(truth, ids, axis=1)).astype("f4"))

    def test_full_width_canonical_boundary(self):
        q = np.full((1, 151936), 1 / 151936, dtype=np.float32)
        wire, audit = w.encode_block(q, [8191], KEY)
        self.assertEqual(audit["wire_bytes"], w.WIRE_BYTES)
        self.assertEqual(audit["cutoff_ties"], 1)
        self.assertEqual([i for i, _ in struct.iter_unpack("<if", wire["TOP32.0"])], list(range(32)))

    def test_fail_closed(self):
        q = toy_rows(3)
        positions = [0, 8, 4]
        wire, _ = w.encode_block(q, positions, KEY)
        for label, payload in wire.items():
            corrupt = {**wire, label: bytes([payload[0] ^ 1]) + payload[1:]}
            with self.assertRaises(ValueError):
                w.verify_block(corrupt, q, positions, KEY)
        for bad in ([0, 1, 1], [0, -2, 1], [1, 8192, 2], [0, 1], [3., 2., 5.]):
            with self.assertRaises(ValueError):
                w.encode_block(q, bad, KEY)
        for replacement in (float("nan"), -1., float("inf"), 1.):
            broken = q.copy()
            broken[0, 0] = replacement
            with self.assertRaises(ValueError):
                w.encode_block(broken, positions, KEY)
        for payload in (b"\xff" * 12, b"\0" * 11):
            with self.assertRaises(ValueError):
                w.histogram_scores([0], payload, vocab=43, conditional=True)
        with self.assertRaises(ValueError):
            w._head_inputs(struct.pack("<id", 0, 0.), rows=1, vocab=43, top=False)

    def test_cpu_batch_contract(self):
        q = toy_rows()
        wire, _ = w.encode_block(q, np.arange(len(q)), KEY)
        z = np.log(q)
        actions = np.arange(len(q), dtype=np.int32)
        source = io.BytesIO()
        for start in range(0, len(q), w.BATCH):
            stop = min(len(q), start + w.BATCH)
            source.write(z[start:stop])
            source.write(actions[start:stop])
            source.write(w._full_logs(q[start:stop], actions[start:stop]))
            for name in w.AUTHOR_LABELS[1:]:
                width = w.WIRE_BYTES[name]
                source.write(wire[name][start*width:stop*width])
        seen = []

        def check_inputs(logits, evidence):
            self.assertEqual(logits.shape, (w.BATCH, q.shape[1]))
            self.assertEqual(evidence["mask"].sum(), w.BATCH)
            if "center_ids" in evidence:
                self.assertNotIn("sampling_vocab_logprobs", evidence)
                self.assertEqual(evidence["center_ids"].dtype, np.int32)
                self.assertEqual(evidence["center_logprobs"].dtype, np.float32)
                seen.append(evidence["center_ids"].shape[-1])
            else:
                seen.append(evidence["sampling_vocab_logprobs"].shape[-1])
            return logits

        source.seek(0)
        result = io.BytesIO()
        w._jax_batches(source, result, len(q), q.shape[1], check_inputs)
        self.assertEqual(seen, [43, 32, 1, 1] * 2)
        result.seek(0)
        for start in range(0, len(q), w.BATCH):
            chunk = z[start:start+w.BATCH]
            for _ in w.AUTHOR_LABELS:
                self.assertEqual(result.read(chunk.nbytes), chunk.tobytes())
        self.assertEqual(len(result.read()), 32)


def check_pinned_jax():
    """Nonuniform learner, one partial batch, independent FP64 analytic oracle."""
    q = toy_rows()
    wire, _ = w.encode_block(q, np.arange(len(q)), KEY)
    z = np.random.default_rng(947).normal(size=q.shape).astype(np.float32)
    actions = np.arange(len(q), dtype=np.int32)
    timing = {}
    actual = w.author_scores(z, actions, q, wire, timing=timing)
    p = np.exp(z.astype(np.float64))
    p /= p.sum(axis=1, keepdims=True)
    y = np.eye(q.shape[1])[actions]
    expected = y - q / q.sum(axis=1, dtype=np.float64, keepdims=True)
    np.testing.assert_allclose(actual["L0"], expected, atol=2e-6, rtol=0)
    row = np.arange(len(q))[:, None]
    for name in w.AUTHOR_LABELS[1:]:
        ids, logmass = w._head_inputs(wire[name], rows=len(q), vocab=q.shape[1],
                                     top=name == "TOP32.0")
        mass = np.exp(logmass.astype(np.float64))
        rho = np.maximum(0., 1.-mass.sum(axis=1)) / np.maximum(1e-6, 1.-p[row, ids].sum(axis=1))
        residual = mass - rho[:, None] * p[row, ids]
        expected = y + (residual.sum(axis=1) - 1.)[:, None] * p
        expected[row, ids] -= residual
        np.testing.assert_allclose(actual[name], expected, atol=2e-6, rtol=0)
    print("Pinned JAX CPU derivatives verified", timing)


if __name__ == "__main__":
    check_pinned_jax()
    unittest.main()
