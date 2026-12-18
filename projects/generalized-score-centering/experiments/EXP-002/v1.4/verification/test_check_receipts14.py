"""Temporary CPU fixtures for the v1.4 offline journal checker."""
from collections import Counter
import json
from pathlib import Path
import shutil
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

RELEASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RELEASE / "code"), str(RELEASE / "verification")]
import check_receipts14 as check
from packet_codec import encode_packet
import stats14
import wires14


def write(path, value, *, seal=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if seal:
        value = dict(data=value, sha256=check.digest(value))
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def group(root, freeze, question, seed):
    """Use the production encoder on small, uneven, full-vocabulary batches."""
    case = root / "seeds" / str(seed)
    folder = case / "smoke"
    attempt = folder / "attempts" / ("000_" + "a"*32)
    payload = attempt / "payload"
    payload.mkdir(parents=True)
    snap = check.read(RELEASE / "inputs.json")["snapshots"][str(seed)]
    policy = dict(model="Qwen3-0.6B", seed=seed, execution=check.digest(freeze), phase="smoke",
                  prompts=[[3]], tokenizer=check.TOKENIZER, sampler=check.SAMPLER,
                  inputs_sha256=check.INPUTS, learner=snap["state"]["bf16_sha256"],
                  snapshot_sha256=snap["sha256"], primary_stream=["v1.0", "probe"])
    write(case / "policies.json", policy)
    outcomes = []
    lengths = [3, 1, 1, 2, 1, 1, 1, 1]
    n = sum(lengths)
    for size in lengths:
        ids = [1]*(size-1) + [check.EOS]
        outcomes.append(dict(tokens=ids, text="", truncated=False, invalid_token=False, reward=0,
                             reason="format", detail="missing_answer", token_sha256=check.digest(ids),
                             q_sha256="d"*64))
    sid = question["semantic_id"]
    keys = [int(check.digest(["v1.0", seed, "probe", sid, i])[:16], 16) % (1 << 63)
            for i in range(0, 8, 2)]
    streams = [dict(seed=key, device="npu:0", draws=16, start=struct.pack("<QQ", key, 0).hex(),
                    end=struct.pack("<QQ", key, 16*12).hex()) for key in keys]
    norms = []
    for i in range(0, 8, 2):
        pair = lengths[i:i+2]
        zeros = [[0., 0.]] * max(pair)
        norms.append(dict(normalization_error=zeros, rounding_error=zeros, lengths=pair,
                          shape=[max(pair), 2, check.VOCAB], raw_sha256="e"*64, effective_sha256="e"*64))
    trace = dict(outcomes=outcomes, semantic_id=sid, prompt=[3], rewards=[0]*8, width=2,
                 valid_tokens=n, row_error=0., rng=dict(streams=streams), advantages=[0.]*8,
                 q_sha256=check.digest(["d"*64]*8), seeds=keys, normalization=norms)
    write(attempt / "trace.json", trace)
    key = check.digest([check.sha(f"EXP-002/v1.3/key/smoke/{seed}/0/{sid}".encode()), check.digest(trace)])
    raw = np.zeros((n, check.VOCAB), np.float32)
    raw[:, :30] = .01
    raw[:, 1] = .36
    raw[:, 30] = .01
    raw[:, check.EOS] = .34
    raw /= raw.sum(axis=1, keepdims=True)
    saved = {k: np.empty((n, width), np.uint8) for k, width in wires14.WIRE_BYTES.items()}
    timing, blocks = [], []
    for i in range(4):
        offset = sum(lengths[:2*i])
        left, right = lengths[2*i:2*i+2]
        positions = np.argsort([*range(0, 2*left, 2), *range(1, 2*right, 2)]) + offset
        wire, block = wires14.encode_block(raw[positions], positions, key)
        for label, data in wire.items():
            saved[label][positions] = np.frombuffer(data, np.uint8).reshape(len(positions), -1)
        ids = np.array([t for entry in outcomes for t in entry["tokens"]])[positions]
        mass = raw[positions, ids] / raw[positions].sum(axis=1, dtype=float)
        blocks.append(dict(block, pair=i, logits_sha256="a"*64, main_q=mass.tolist()))
        timings = dict.fromkeys(check.LABELS, 1.)
        timing.append(dict(pair=i, valid_tokens=len(positions), device=f"npu:{i%2}", sum_error=1e-7,
                           jax_s=.5, vjp_s=timings, cotangent_s=timings))
    for name, data in saved.items():
        (payload / (name.replace(".", "_") + ".bin")).write_bytes(data.tobytes())
    charges = dict(lengths=lengths, valid_tokens=n, conditional_resamples=23*n, wire_bytes=328*n,
                   audit_replica_bytes=36*n, auxiliary_calls={k: n*v for k, v in stats14.CALLS.items()},
                   payload_bytes={k: n*v for k, v in stats14.WIDTHS.items()})
    proof = dict(key=key, blocks=blocks, **charges,
                 payload_sha256={p.name: check.sha(p.read_bytes()) for p in payload.iterdir()})
    write(payload / "auxiliary.json", proof, seal=False)
    write(payload / "cost.json", dict(timing=timing, serialization_s=.1), seal=False)
    row = dict(seed=seed, execution=check.digest(freeze), pid=10, index=0, phase="smoke",
               previous=check.digest(policy), trace_sha256=check.digest(trace), aux_key=key,
               aux_sha256=check.digest(proof), payload_files=check.files(payload),
               trace_path=(attempt / "trace.json").relative_to(root).as_posix(),
               payload_path=payload.relative_to(root).as_posix(), split_index=0, semantic_id=sid,
               rewards=[0]*8, smoke_coefficients=True, coefficients=[1/8]+[-1/56]*7,
               labels=list(check.LABELS), gram=np.eye(12).tolist(), hbm_peak_bytes=[5, 6], max_rss_kib=1,
               elapsed_s=50., gram_s=.5, sample_s=1., serialization_s=.1, timing=timing,
               audit_json_bytes=sum(p.stat().st_size for p in payload.glob("*.json")), **charges)
    write(folder / "row_000.json", row)
    replay = folder / "replays" / ("000_" + "b"*32)
    shutil.copytree(attempt, replay)
    write(replay / "verified.json", dict(row_sha256=check.digest(row), execution=check.digest(freeze),
          trace_sha256=check.digest(trace), aux_sha256=check.digest(proof), pid=11, replay_s=1.,
          replay_files=check.files(replay / "payload")))
    write(case / "finished.json", dict(seed=seed, execution=check.digest(freeze), rows=[check.digest(row)]))
    return replay


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "RUN-006"
        self.out = self.root.parent / "audit"
        self.inputs = check.read(RELEASE / "inputs.json")
        names = ["code/stats14.py", "code/worker14.py", "inputs.json"]
        self.freeze = dict(protocol="EXP-002/v1.4", git_sha="a"*40, run=self.root.name, mode="smoke",
                           seed_slots=list(check.SEEDS), pairs=["0,1", "2,3", "4,5"],
                           inputs_sha256=check.INPUTS, losses_sha256=self.inputs["loss_file"],
                           files={k: check.sha((RELEASE / k).read_bytes()) for k in names})
        self.freeze["freeze_sha256"] = check.digest(self.freeze)
        write(self.root / "execution_freeze.json", self.freeze, seal=False)

    def add(self, slot):
        return group(self.root, self.freeze, self.inputs["smoke"]["0"], check.SEEDS[slot])

    def audit(self):
        return check.audit(self.root, RELEASE, "smoke", self.out)

    def test_three_pairs_replay_and_immutable_results(self):
        for slot in range(3):
            self.add(slot)
        report = self.audit()
        self.assertEqual(report["status"], "COMPLETE")
        self.assertEqual(report["checks"]["vjp_calls"], 3 * 4 * 12)
        self.assertEqual(report["checks"]["histogram_pairs"], 3 * 11 * 2)
        self.assertGreater(report["checks"]["verified_resampling"], 0)
        self.assertEqual(len(report["replays"]), 3)
        self.assertTrue((self.out / "report.md").exists())
        self.assertEqual(len(check.table(self.out / "metrics.csv")), 21)
        with self.assertRaises(FileExistsError):
            self.audit()

    def test_broken_seal_replay_omission_and_partial_run(self):
        replay = self.add(1)
        marker = replay / "verified.json"
        record = check.envelope(marker)
        write(marker, dict(record, pid=10))
        with self.assertRaisesRegex(ValueError, "Replay identity"):
            self.audit()
        marker.unlink()
        with self.assertRaisesRegex(ValueError, "without a verified restart"):
            self.audit()
        write(marker, record)
        path = self.root / "seeds" / str(check.SEEDS[1]) / "smoke" / "row_000.json"
        original = path.read_bytes()
        write(path, dict(check.envelope(path), previous="a"*64))
        with self.assertRaisesRegex(ValueError, "Broken chain"):
            self.audit()
        path.write_bytes(original)
        self.assertEqual(self.audit()["status"], "PARTIAL")
        self.assertFalse(check.table(self.out / "bootstrap.csv"))

    def test_corrupt_replay_rehashed_payload(self):
        replay = self.add(0)
        packet = replay / "payload" / "C23_1.bin"
        packet.write_bytes(bytes(packet.stat().st_size))
        marker = replay / "verified.json"
        refreshed = dict(check.envelope(marker), replay_files=check.files(packet.parent))
        write(marker, refreshed)
        with self.assertRaisesRegex(ValueError, "Replayed bytes changed"):
            self.audit()
        self.assertFalse(self.out.exists())

    def test_packet_and_conditional_errors(self):
        for size in range(1, 7):
            ids = tuple(range(check.VOCAB-size, check.VOCAB))
            counts = (7-size,) + (1,)*(size-1)
            for copies in (0, 23):
                extra = tuple(copies*x for x in reversed(counts))
                packet = encode_packet(ids, counts, extra, copies=copies)
                self.assertEqual(check.decode(packet, copies), (ids, counts, extra))
        with self.assertRaises(ValueError):
            check.decode(b"\xff"*12, 23)
        with self.assertRaisesRegex(ValueError, "Conditional count"):
            check.check_resamples((0, 1), (23*5, 23), np.zeros(23), {}, {0: .5, 1: .5})
        unknown = check.check_resamples((0, 1), (23, 23*5), np.zeros(23), {}, {1: .5})
        self.assertEqual(unknown, "undisclosed_mass")

    def test_grade_and_gram(self):
        question = self.inputs["smoke"]["0"]
        text = "<answer>1</answer><answer>77 + 65 + 60 + 19</answer><answer>"
        self.assertEqual(check.grade(dict(text=text, invalid_token=False), question), ("correct", "correct"))
        vectors = [2, 4, 0, 5, -1, 3, 1, 2.1, 1, -1, 3, -3]
        row = dict(labels=check.LABELS, coefficients=[.5, -.5], gram=np.outer(vectors, vectors))
        stats, identities = check.quadratic_checks(row)
        self.assertEqual(stats["MC6"], (4., -4., 8.))
        self.assertEqual(identities[1, "direct"], (3., 1., 1.))
        self.assertEqual(identities[0, "difference"], (-8., 4., -6.))
        row["gram"][0, 0] = -1
        with self.assertRaises(ValueError):
            check.quadratic_checks(row)

    def test_bootstrap_recomputed_and_changed_value_rejected(self):
        rows = []
        for slot, seed in enumerate(check.SEEDS):
            for index in range(8):
                number = 544+slot*8+index
                active = index % 4 == 0
                directions = [3, 10+slot, 5, 9, 1, 5+index, 6, 3.2, 1+slot, -1, 3, -3]
                gram = np.outer(directions, directions) if active else np.zeros((12, 12))
                rows.append(dict(seed=seed, phase="development", index=index, split_index=number,
                                 semantic_id=str(number), lengths=[1]*8, valid_tokens=8, labels=check.LABELS,
                                 rewards=[int(active)]+[0]*7, elapsed_s=2., sample_s=1., gram_s=.2,
                                 coefficients=[1/8]+[-1/56]*7 if active else [0.]*8, gram=gram.tolist(),
                                 payload_bytes={k: 8*v for k, v in stats14.WIDTHS.items()}))
        summary = stats14.summarize(rows, self.out)
        check.verify_statistics(rows, summary, self.out)
        summary["comparisons"]["development"]["C23_vs_MC6"]["gain"] = -999
        with self.assertRaisesRegex(ValueError, "Independent gain mismatch"):
            check.verify_statistics(rows, summary, self.out)


if __name__ == "__main__":
    unittest.main()
