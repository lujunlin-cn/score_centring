"""CPU regression tests. Only synthetic receipts in disposable test directories."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze
import receipts
from messages import LABELS, SEEDS, VOCAB, digest, encode, question_key
from stats import validate_gram


RELEASE = "1" * 64


def directions(scale=1):
    # Two different hits and oracle means; the first replica gets worse.
    rows = dict(L0=[3, 0], TOP32=[3, 1], TOP128=[3, 0])
    for i, (m, c, u) in enumerate(((1, 2, 0), (7, 1, 2))):
        rows[f"MC6.{i}"] = [3, m]
        rows[f"C23.{i}"] = [3, c]
        rows[f"U.{i}"] = [3, u]
        rows[f"DMC6.{i}"] = [0, m]
        rows[f"DC23.{i}"] = [0, c]
    return np.array([rows[key] for key in LABELS], dtype=np.float64) * scale


def write(path, data):
    raw = (json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n").encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def make_group(seed_dir, identity_sha, seed, i, question, *, constant=False):
    folder = seed_dir / f"group_{i:03d}"
    folder.mkdir()
    sid = question["semantic_id"]
    keys = [int(digest(["v1.0", seed, "probe", sid, offset])[:16], 16) & ((1 << 63) - 1)
            for offset in range(0, 8, 2)]
    rewards = [int(not constant)] + [0] * 7
    tokens = [receipts.EOS]
    correct = dict(reward=1, reason="correct", detail="correct", text=f"<answer>{question['proof']}</answer>")
    wrong = dict(reward=0, reason="format", detail="missing_answer", text="")
    outcomes = [dict(correct if value else wrong, tokens=tokens, truncated=False, invalid_token=False,
                     q_sha256=RELEASE, token_sha256=digest(tokens)) for value in rewards]
    norm = dict(shape=[1, 2, VOCAB], lengths=[1, 1], raw_sha256=RELEASE, effective_sha256=RELEASE,
                normalization_error=[[0., 0.]], rounding_error=[[0., 0.]])
    streams = [dict(seed=k, device="npu:0", start="00", end="01", draws=16) for k in keys]
    trace = dict(semantic_id=sid, prompt=[10], width=2, outcomes=outcomes, valid_tokens=8,
                 row_error=0., rewards=rewards, seeds=keys, q_sha256=digest([RELEASE]*8),
                 normalization=[norm]*4, rng=dict(streams=streams),
                 advantages=[2*r-sum(rewards)/4 for r in rewards])
    trace_hash = write(folder / "trace.json", trace)
    key = question_key("d14-confirmation", seed, question, trace)
    q = np.zeros((2, VOCAB), dtype=np.float32)
    q[:, :256] = 1/256
    meta = dict(lengths=[1]*8, key=key, pairs=[])
    for lane in range(4):
        block = folder / f"pair_{lane}"
        block.mkdir()
        packets, audit = encode(q, np.arange(2*lane, 2*lane+2), key)
        meta["pairs"].append(audit)
        for name, data in packets.items():
            (block / (name + ".bin")).write_bytes(data)
    manifest = folder / "packets.json"
    packets_sha = write(manifest, meta)
    parity = dict(mode="same_weights", checked=2, passed=True, max_error=1e-7)
    workers = [dict(rank=r, signature=RELEASE, parameter_count=receipts.PARAMETERS,
                    parity=[parity]*4, decode_s=0., backward_s=0., gram_s=0.) for r in (0, 1)]
    cost = {k: 0. for k in receipts.TIMES}
    cost.update(wire_bytes=1328*8, oracle_bytes=144*8, conditional_resamples=23*8,
                auxiliary_draws=6*8, full_row_equivalent_bytes=607744*8,
                both_replicas_draws=12*8, both_replicas_resamples=46*8,
                audit_replica_bytes=24*8, audit_json_bytes=manifest.stat().st_size)
    vectors = directions(0 if constant else (i+1))
    row = dict(phase="confirmation", seed=seed, semantic_id=sid, split_index=question["split_index"],
               index=i, identity_sha256=identity_sha, trace_sha256=trace_hash, packets_sha256=packets_sha,
               labels=LABELS, valid_tokens=8, rewards=rewards, cost=cost, workers=workers,
               gram=(vectors @ vectors.T).tolist())
    checksum = write(folder / "row.json", row)
    write(folder / "seal.json", checksum)
    return checksum


def make_seed(root, seed, count):
    start = 24 * SEEDS.index(seed)
    block = receipts.frozen_questions()[start:start + 24]
    folder = root / str(seed)
    folder.mkdir()
    manifest = dict(protocol="EXP-003/v0.5", model="Qwen3-14B", seed=seed, phase="confirmation",
                    source="official-initial", release=RELEASE, updates=0, model_sha256=receipts.MODEL_SHA,
                    split=receipts.IDS_SHA, questions=[q["semantic_id"] for q in block],
                    prompts=digest([[10]]*24), labels=LABELS, run="run-001", git_sha="2"*40)
    pin = write(folder / "identity.json", manifest)
    hashes = [make_group(folder, pin, seed, i, q, constant=i == 0) for i, q in enumerate(block[:count])]
    if count == 24:
        write(folder / "complete.json", dict(seed=seed, identity_sha256=pin, phase="confirmation",
                                             groups=24, rows=hashes))


class GramTests(unittest.TestCase):
    def test_paired_distances_and_sign(self):
        values = directions()
        result = validate_gram(values @ values.T, True)
        self.assertEqual(result["mse"]["MC6"], (1 + 49)/2)
        self.assertEqual(result["mse"]["C23"], (4 + 1)/2)
        self.assertEqual(result["mse"]["TOP32"], 1)
        self.assertEqual(result["mse"]["TOP128"], 0)
        self.assertEqual(result["W_M"], (1 + 25)/2)
        self.assertEqual(result["W_C"], (4 + 1)/2)
        self.assertEqual([d["mse_reduction"] for d in result["diagnostics"]], [-3, -3, 48, 48])
        self.assertTrue(all(d["identity_roundoff"] == 0 for d in result["diagnostics"]))

    def test_gram_rejection(self):
        zero = np.zeros((13, 13))
        self.assertEqual(validate_gram(zero, False)["W_M"], 0)
        with self.assertRaises(ValueError):
            validate_gram(zero, True)
        with self.assertRaises(ValueError):
            validate_gram(np.eye(13), False)
        for field, value in [((0, 0), np.nan), ((2, 2), -1), ((1, 0), .5), ((2, 0), np.inf)]:
            g = np.eye(13)
            g[field] = value
            with self.assertRaises(ValueError):
                validate_gram(g, True)
        # Just inside PSD roundoff tolerance but gives a negative squared distance.
        g = np.eye(13)
        g[1, 2] = g[2, 1] = 1 + 1e-12
        with self.assertRaisesRegex(ValueError, "Negative squared distance"):
            validate_gram(g, True)
        # A large L0 would obscure the small indefinite block in a raw PSD test.
        g[0, 0] = 1e30
        g[1, 2] = g[2, 1] = -1.1
        with self.assertRaisesRegex(ValueError, "indefinite"):
            validate_gram(g, True)
        g[1, 1] = 0
        with self.assertRaisesRegex(ValueError, "zero vector"):
            validate_gram(g, True)


class AnalysisTests(unittest.TestCase):
    def test_ratio_of_averages_and_seed_weight_after_deletion(self):
        x = np.zeros((3, 24, 10))
        x[..., 3] = np.array([[2], [5], [8]])
        x[..., 4] = 1
        x[0, 0, 3] = 100
        rows = [dict(seed=s, index=i, split_index=i, semantic_id=str(i)) for s in SEEDS for i in range(24)]
        keys, deleted = zip(*analyze._deletions(x, rows))
        self.assertEqual(len(keys), 75)
        self.assertEqual(keys[1]["index"], 0)
        observed = analyze._statistics(deleted[1])
        self.assertAlmostEqual(observed["C23_vs_MC6"], 1 - 1/5)
        self.assertTrue(np.isnan(observed["within_ratio"]))
        self.assertEqual(observed["d"], 0)

    def test_coverage_decision_and_stability(self):
        rows = [dict(seed=s, index=i, split_index=i, semantic_id=str(i)) for s in SEEDS for i in range(24)]
        for direct, difference, mixed, expected in [
            (10, 10, 7, "UNRESOLVED"), (10, 10, 8, "PASS_PRIMARY"),
            (21, 21, 24, "REVERSED"), (20, 20, 24, "BELOW_TARGET"),
            (19, 19, 24, "UNRESOLVED"), (10, 21, 24, "UNRESOLVED"),
            (10, 19.5, 24, "UNRESOLVED"), (19-1e-11, 19-1e-11, 24, "UNRESOLVED")
        ]:
            for row in rows:
                row.update(mse=dict.fromkeys(analyze.METHODS, 0.), W_M=0., W_C=0.)
                if row["index"] < mixed:
                    row["mse"].update(MC6=20., DMC6=20., C23=direct, DC23=difference)
            with self.subTest(candidate=direct, path=difference, mixed=mixed), TemporaryDirectory() as temp:
                result = analyze._estimates(rows, [dict(mixed=mixed)]*3, Path(temp))
                self.assertEqual(result["primary"]["decision"], expected)
                self.assertEqual(result["statistics"]["within_ratio"]["invalid_resamples"], 5000)
                self.assertIsNone(result["statistics"]["within_ratio"]["estimate"])
                self.assertIsNone(result["statistics"]["within_ratio"]["ci95"])

    def test_started_without_committed_question(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "No confirmation records"):
                receipts.read_run(root, RELEASE)
            make_seed(root, SEEDS[0], 0)
            result = analyze.summarize(root, root / "startup", RELEASE)
            self.assertEqual(result["status"], "PARTIAL")
            self.assertEqual(result["groups"], 0)
            self.assertEqual(result["bootstrap"]["draws"], 0)
            with self.assertRaisesRegex(ValueError, "identity"):
                receipts.read_run(root, "0" * 64)

    def test_partial_readout_and_corruption(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_seed(root, SEEDS[0], 1)
            out = root / "partial"
            result = analyze.summarize(root, out, RELEASE)
            self.assertEqual(result["status"], "PARTIAL")
            self.assertEqual(result["primary"]["decision"], "UNRESOLVED")
            self.assertEqual(result["bootstrap"]["draws"], 0)
            self.assertFalse((out / "metrics.csv").exists())
            with self.assertRaises(FileExistsError):
                analyze.summarize(root, out, RELEASE)
            seed = root / str(SEEDS[0])
            path = seed / "group_000/pair_0/TOP128.bin"
            data = path.read_bytes()
            path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
            with self.assertRaisesRegex(ValueError, "digest changed"):
                receipts.read_run(root, RELEASE)
            path.write_bytes(data)
            group = seed / "group_000"
            row = json.loads((group / "row.json").read_bytes())
            for key, value in (("phase", "smoke"), ("semantic_id", "wrong"), ("labels", list(reversed(LABELS)))):
                write(group / "seal.json", write(group / "row.json", {**row, key: value}))
                with self.assertRaisesRegex(ValueError, "binding"):
                    receipts.read_run(root, RELEASE)
            row["workers"][0]["parity"][0]["max_error"] = 2.00001e-6
            write(group / "seal.json", write(group / "row.json", row))
            with self.assertRaisesRegex(ValueError, "probability"):
                receipts.read_run(root, RELEASE)

    def test_full_readout(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in SEEDS:
                make_seed(root, seed, 24)
            out = root / "full"
            result = analyze.summarize(root, out, RELEASE)
            self.assertEqual(result["identity_checks"], 288)
            self.assertEqual(result["status"], "COMPLETE")
            self.assertEqual(result["reversals"], dict(direct=69, difference=69))
            self.assertEqual(result["cost_totals"]["wire_bytes"], 1328*8*72)
            self.assertEqual(result["cost_totals"]["oracle_bytes"], 144*8*72)
            self.assertEqual(result["primary"]["decision"], "PASS_PRIMARY")
            metrics = result["statistics"]
            self.assertAlmostEqual(metrics["C23_vs_MC6"]["estimate"], .9)
            self.assertAlmostEqual(metrics["within_ratio"]["estimate"], 2.5/13)
            self.assertAlmostEqual(metrics["ratio_minus_target"]["estimate"], 2.5/13 - 1/24)
            self.assertAlmostEqual(metrics["d"]["estimate"], (2.5-13/24)*sum(i*i for i in range(2,25))/24)
            with (out / "bootstrap.csv").open() as file:
                draws = list(csv.DictReader(file))
            self.assertEqual(len(draws), 5000)
            expected = np.random.Generator(np.random.PCG64(20261217)).integers(24, size=(5000,3,24), dtype=np.int64)
            factor = np.where(expected == 0, 0, (expected+1)**2).mean(axis=(1,2))
            for key, value in (("W_C", 2.5), ("W_M", 13), ("d", 2.5-13/24), ("TOP32", 1)):
                np.testing.assert_allclose([float(r[key]) for r in draws], value*factor)
                np.testing.assert_allclose(metrics[key]["ci95"], np.quantile(value*factor, [.025,.975]))
            complete = root / str(SEEDS[0]) / "complete.json"
            metadata = json.loads(complete.read_bytes())
            metadata["rows"].reverse()
            write(complete, metadata)
            with self.assertRaisesRegex(ValueError, "final seal"):
                receipts.read_run(root, RELEASE)


if __name__ == "__main__":
    unittest.main()
