import hashlib
import math
import struct
import unittest

import numpy as np

from estimators12 import METHODS, build_block, group_payload


def auxiliary(key, replica, domain, index):
    raw = f"EXP-002/v1.2/aux/{key}/{replica}/{domain}/{index}".encode()
    return np.random.PCG64(int.from_bytes(hashlib.sha256(raw).digest(), "little"))


def midpoint(gen):
    return ((int(gen.random_raw()) >> 12) + 0.5) / 2**52


def digest_key(label):
    return hashlib.sha256(label.encode()).hexdigest()


class EstimatorBlockTests(unittest.TestCase):
    def setUp(self):
        self.q = np.asarray([
            [0.40, 0.30, 0.20, 0.10, 0.0, 0.0, 0.0, 0.0],
            [0.10, 0.20, 0.30, 0.40, 0.0, 0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0],
            [0.05, 0.15, 0.20, 0.60, 0.0, 0.0, 0.0, 0.0],
        ], dtype=np.float32)
        self.p = np.asarray([
            [0.30, 0.30, 0.20, 0.20, 0.0, 0.0, 0.0, 0.0],
            [0.20, 0.20, 0.20, 0.40, 0.0, 0.0, 0.0, 0.0],
            [0.10, 0.20, 0.30, 0.40, 0.0, 0.0, 0.0, 0.0],
            [0.10, 0.10, 0.20, 0.60, 0.0, 0.0, 0.0, 0.0],
        ], dtype=np.float32)
        self.key = digest_key("estimators12-test")

    def block(self, q=None, p=None, positions=None):
        return build_block(q if q is not None else self.q,
                           p if p is not None else self.p,
                           key=self.key,
                           positions=positions if positions is not None else np.arange(4),
                           total_tokens=4, replica=0)

    def test_replay_is_deterministic_and_positions_are_preserved(self):
        first = self.block(positions=np.asarray([3, 1, 2, 0]))
        second = self.block(positions=np.asarray([3, 1, 2, 0]))
        self.assertEqual(first.metadata["positions"], [3, 1, 2, 0])
        self.assertEqual(first.metadata["clock_sha256"], second.metadata["clock_sha256"])
        for method in METHODS:
            if method in ("MC24", "MC32"):
                group_payload([first], method)
                group_payload([second], method)
            self.assertEqual(first.payload(method), second.payload(method))
            np.testing.assert_array_equal(first.cotangent(method, self.q, self.p),
                                          second.cotangent(method, self.q, self.p))

    def test_probability_revealing_mc_is_identical(self):
        block = self.block()
        np.testing.assert_array_equal(block.cotangent("MC", self.q, self.p),
                                      block.cotangent("P", self.q, self.p))
        self.assertEqual(len(block.payload("MC")), 16)
        self.assertEqual(len(block.payload("P")), 48)

    def test_equal_distributions_have_zero_control_estimators(self):
        block = self.block(q=self.p.copy(), p=self.p.copy())
        np.testing.assert_array_equal(block.cotangent("G", self.p, self.p), np.zeros_like(self.p))
        for method in ("G", "Ptail", "TOP32"):
            self.assertLess(float(np.max(np.abs(block.cotangent(method, self.p, self.p)))), 2e-6)

    def test_clock_packets_and_mc_packing(self):
        block = self.block()
        self.assertEqual(len(block.payload("C24")), 12)
        self.assertEqual(len(block.payload("C32")), 16)
        for method, bits in (("MC24", 24), ("MC32", 32)):
            payload = group_payload([block], method)
            expected_ids = (bits * 4) // 18
            self.assertLessEqual(len(payload) * 8, bits * 4 + 7)
            self.assertEqual(len(block.payload(method)), len(payload))
            self.assertEqual(expected_ids, 5 if bits == 24 else 7)
            self.assertEqual(block.cotangent(method, self.q, self.p).shape, self.q.shape)

    def test_top32_has_sparse_head_payload(self):
        block = self.block()
        payload = block.payload("TOP32")
        self.assertEqual(len(payload), 4 * 8 * (4 + 8))
        value = block.cotangent("TOP32", self.q, self.p)
        self.assertEqual(value.dtype, np.float32)
        self.assertTrue(np.isfinite(value).all())

    def test_group_payload_requires_complete_unique_positions(self):
        left = build_block(self.q[:2], self.p[:2], key=self.key,
                           positions=[0, 2], total_tokens=4, replica=0)
        right = build_block(self.q[2:], self.p[2:], key=self.key,
                            positions=[1, 3], total_tokens=4, replica=0)
        payload = group_payload([right, left], "MC24")
        self.assertGreater(len(payload), 0)
        with self.assertRaises(ValueError):
            group_payload([left, left], "MC24")

    def test_uneven_partitions_match_contiguous_payload_and_cotangent(self):
        full = self.block()
        parts = []
        for subset in ([3, 1], [0], [2]):
            block = build_block(self.q[subset], self.p[subset], key=self.key,
                                positions=subset, total_tokens=4, replica=0)
            parts.append(block)
        for method in METHODS:
            expected = group_payload([full], method)
            self.assertEqual(group_payload(parts, method), expected)
            self.assertEqual(group_payload(reversed(parts), method), expected)
            dense = full.cotangent(method, self.q, self.p)
            for item in parts:
                idx = item.positions
                observed = item.cotangent(method, self.q[idx], self.p[idx])
                np.testing.assert_array_equal(observed, dense[idx])

    def test_dense_score_table_and_true_payload_decode(self):
        rng = np.random.default_rng(679)
        n, vocab = 17, 47
        q = rng.dirichlet(np.full(vocab, 0.4), size=n).astype(np.float32)
        p = rng.dirichlet(np.full(vocab, 0.5), size=n).astype(np.float32)
        q[0] = 1 / vocab
        for replica in (0, 1):
            block = build_block(q, p, key=self.key, positions=np.arange(n),
                                total_tokens=n, replica=replica)
            raw = {method: group_payload([block], method) for method in METHODS}
            actual = {method: block.cotangent(method, q, p) for method in METHODS}
            np.testing.assert_array_equal(actual["MC"], actual["P"])
            self.assertEqual(raw["G"], raw["MC"])
            self.assertEqual(raw["J"], raw["P"])
            self.assertEqual(raw["Ptail"], raw["P"])
            packed = {}
            for bits in (24, 32):
                name = f"MC{bits}"
                value = int.from_bytes(raw[name], "little")
                count = bits*n//18
                order = np.random.Generator(auxiliary(self.key, replica, f"perm{bits}", n))
                second = set(order.permutation(n)[:count-n])
                for j in range(n):
                    ids = []
                    for _ in range(1+int(j in second)):
                        ids.append(value % (1 << 18))
                        value >>= 18
                    packed[name, j] = ids
                self.assertEqual(value, 0)
                self.assertEqual(len(raw[name]), (count*18+7)//8)
            for pos in range(n):
                u = q[pos].astype(np.float64)
                u /= u.sum()
                v = p[pos].astype(np.float64)
                v /= v.sum()
                gen = auxiliary(self.key, replica, "primary", pos)
                clocks = np.array([-math.log1p(-midpoint(gen)) for _ in range(vocab)])
                x, y = np.argmin(clocks/u), np.argmin(clocks/v)
                self.assertEqual(struct.unpack_from("<I", raw["MC"], 4*pos)[0], x)
                self.assertEqual(struct.unpack_from("<Id", raw["P"], 12*pos), (x, u[x]))
                eye = np.eye(vocab)
                table = {"MC": eye[x], "G": eye[x]-eye[y]}
                for name, head in (("TOP32",np.argsort(-u, kind="stable")[:32]),
                                   ("Ptail", [x])):
                    decoded = [struct.unpack_from("<Id", raw[name], 12*(pos*len(head)+j))
                               for j in range(len(head))]
                    self.assertEqual(decoded, [(i, u[i]) for i in head])
                    tail = np.ones(vocab, dtype=bool)
                    tail[head] = False
                    a = u.copy()
                    a[tail] = v[tail] * (1-math.fsum(u[head])) / v[tail].sum()
                    table[name] = a
                for bits in (24,32):
                    name = f"MC{bits}"
                    ids = packed[name, pos]
                    self.assertEqual(ids[0], x)
                    if len(ids) == 2:
                        gen = auxiliary(self.key, replica, name + "/extra", pos)
                        other = [-math.log1p(-midpoint(gen))/weight for weight in u]
                        self.assertEqual(ids[1], np.argmin(other))
                    table[name] = eye[ids].mean(axis=0)
                for name in ("J","C24","C32"):
                    t = clocks[x]/u[x]
                    if name.startswith("C"):
                        bits = int(name[1:])
                        width = bits//8
                        code = int.from_bytes(raw[name][pos*width:(pos+1)*width], "little")
                        index, action = divmod(code,vocab)
                        self.assertEqual(action,x)
                        lower = math.log(4096)/4095
                        bins = (1 << bits)//vocab - 2
                        if not lower <= t <= 4096*lower:
                            self.assertEqual(index, bins+1)
                            table[name] = eye[x]
                            continue
                        h = math.log(4096)/bins
                        seed = auxiliary(self.key, replica, name+"/dither", pos)
                        noise = midpoint(seed)
                        self.assertEqual(index, math.floor(math.log(t/lower)/h+noise))
                        t = lower * math.exp(h*(index-noise))
                    gamma = 0.7378079135542791
                    a = -gamma*np.array([max(0., t*v[i]-clocks[i]) +
                                        int(i!=x and t*v[i]>clocks[i]) for i in range(vocab)])
                    a[x] += 1-gamma*min(1.,t*v[x]/clocks[x])
                    table[name] = a
                # Apply the full score table explicitly, using the softmax Jacobian.
                for name, a in table.items():
                    error = (u-a) @ (eye - v)
                    np.testing.assert_allclose(actual[name][pos], error, atol=2e-7, rtol=2e-7)

    def test_invalid_probability_and_key_are_rejected(self):
        with self.assertRaises(ValueError):
            build_block(self.q, self.p, key="bad", positions=np.arange(4), total_tokens=4, replica=0)
        bad = self.q.copy()
        bad[0, 0] = -0.1
        with self.assertRaises(ValueError):
            self.block(q=bad)


if __name__ == "__main__":
    unittest.main()
