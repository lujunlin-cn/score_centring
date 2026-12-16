"""CPU fault injection for the frozen-snapshot pair and portable receipts."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import worker12 as worker
import input12
import policy
import torch
from interfaces import advantages, decode
from runtime11 import SEEDS, digest
from stats12 import LABELS
from test_train11 import portable_publish
from test_worker11 import changed, draw, model, Tokenizer


class FrozenTokenizer(Tokenizer):
    eos_token_id = 151645

    def decode(self, ids, **kwargs):
        return "wrong"


def sample(sampler, tokenizer, valid, question, prompt, seed, purpose):
    trace, parts = draw(sampler, Tokenizer(), valid, question, prompt, seed, purpose)
    for i, item in enumerate(trace["outcomes"]):
        ids = [*item["tokens"][:-1], tokenizer.eos_token_id]
        outcome = decode(tokenizer, valid, ids, question)
        trace["outcomes"][i] = dict(outcome, q_sha256=item["q_sha256"])
    trace["rewards"] = [x["reward"] for x in trace["outcomes"]]
    trace["advantages"] = advantages(trace["rewards"])
    return trace, parts


def measure(models, trace, parts, key, folder, *, smoke, replay):
    # 32 tokens in each test group, with 42 and 56 packed 18-bit draws.
    bill = dict(MC=128, P=384, G=128, J=384, Ptail=384, MC24=95, MC32=126, C24=96,
                C32=128, TOP32=32*32*12)
    files = {}
    for method, size in bill.items():
        for replica in range(2):
            path = folder / f"{method}_{replica}.bin"
            path.write_bytes(bytes(size))
            files[path.name] = worker.sha(path)
    proof = dict(key=key, payload_sha256=files)
    portable_publish(folder / "auxiliary.json", proof)
    portable_publish(folder / "cost.json", [int(replay)])
    coefficients = [0.125] + [-0.125/7]*7 if smoke else [0.]*8
    result = dict(aux_sha256=digest(proof), payload_bytes=bill, valid_tokens=32,
                  lengths=[4]*8, rewards=trace["rewards"], smoke_coefficients=smoke,
                  coefficients=coefficients)
    if not replay:
        data = [[int(i == j and smoke) for j in LABELS] for i in LABELS]
        result.update(gram=data, gram_s=.01, labels=list(LABELS))
    return result


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.seed = SEEDS[0]
        self.case = self.root / "seeds" / str(self.seed)
        freeze = dict(code="frozen", protocol="v1.2")
        self.identity = digest(freeze)
        portable_publish(self.root / "execution_freeze.json", freeze)
        self.tokenizer = FrozenTokenizer()
        self.resources = model(1), [model(2), model(2)], self.tokenizer, set(range(8)) | {151645}
        self.plan = {phase: [(q, [q["split_index"], 1]) for q in input12.cases(self.seed, phase)]
                     for phase in ("cal", "confirm", "smoke")}
        self.measure = Mock(side_effect=measure)
        self.enterContext(patch.dict(sys.modules, {"measure12": SimpleNamespace(measure=self.measure)}))
        self.enterContext(patch.object(worker.worker11, "publish", portable_publish))
        self.draw = self.enterContext(patch.object(worker.runtime11, "draw", side_effect=sample))

    def one(self, phase, index, previous=None):
        return worker._one(self.root, self.seed, phase, index, self.plan[phase][index], self.identity,
                           self.resources, previous)

    def journal(self):
        plan = dict(cal=self.plan["cal"], confirm=self.plan["confirm"][:2])
        return worker._journal(self.root, self.seed, plan, self.identity, self.resources)

    def seed_barriers(self):
        for seed in SEEDS[1:]:
            seal = dict(seed=seed, execution=self.identity, rows=[digest(i) for i in range(8)])
            worker.record(self.root / "seeds" / str(seed) / "calibration.json", seal)
            worker.record(self.root / "barriers" / "calibration" / f"{seed}.json",
                          dict(seed=seed, execution=self.identity, phase="calibration", sha256=digest(seal)))

    def test_boundary_replay_and_interrupted_attempts(self):
        self.seed_barriers()
        self.one("cal", 0)
        self.measure.side_effect = InterruptedError
        with self.assertRaises(InterruptedError):
            self.one("cal", 1)
        self.measure.side_effect = measure
        rows = self.journal()
        self.assertEqual([r["phase"] for r in rows], ["cal"]*8 + ["confirm"]*2)
        self.assertEqual(len(list((self.case / "cal" / "attempts").glob("001_*/trace.json"))), 2)
        self.assertEqual(len(list((self.case / "cal" / "replays").glob("000_*/verified.json"))), 1)
        calls = self.measure.call_count
        self.assertEqual(self.journal(), rows)
        self.assertEqual(self.measure.call_count, calls+1)
        self.assertTrue(self.measure.call_args.kwargs["replay"])
        self.assertEqual(self.measure.call_args.args[1]["semantic_id"], rows[-1]["semantic_id"])

    def test_missing_journal_and_confirmation_without_barrier(self):
        self.one("cal", 1)
        with self.assertRaisesRegex(ValueError, "Noncontiguous"):
            self.journal()
        self.one("cal", 0)
        self.one("confirm", 0)
        with self.assertRaisesRegex(ValueError, "without calibration"):
            self.journal()

    def test_cross_seed_calibration_changes_rejected_before_confirmation_replay(self):
        self.seed_barriers()
        self.journal()
        old_calls = self.measure.call_count
        path = self.root / "seeds" / str(SEEDS[1]) / "calibration.json"
        with changed(path, lambda data: data["rows"].pop()), self.assertRaisesRegex(ValueError, "Stale"):
            self.journal()
        with changed(self.case / "cal" / "row_007.json"), self.assertRaisesRegex(ValueError, "incomplete"):
            self.journal()
        self.assertEqual(self.measure.call_count, old_calls)

    def test_integrity_of_traces_auxiliary_receipts_and_bytes(self):
        row = self.one("cal", 0)
        with changed(self.root / row["trace_path"], lambda trace: trace.update(valid_tokens=1)):
            with self.assertRaisesRegex(ValueError, "Changed evidence"):
                self.journal()
        with changed(self.case / "cal" / "row_000.json", lambda r: r.update(aux_sha256=digest("bad"))):
            with self.assertRaisesRegex(ValueError, "Auxiliary"):
                self.journal()
        (self.root / row["payload_path"] / "MC_0.bin").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Auxiliary"):
            self.journal()

    def test_replay_refuses_changed_primary_or_auxiliary(self):
        row = self.one("smoke", 0)
        with self.assertRaisesRegex(ValueError, "primary trace"):
            self.one("smoke", 0, dict(row, trace_sha256=digest("different")))
        with self.assertRaisesRegex(ValueError, "aux_sha256"):
            self.one("smoke", 0, dict(row, aux_sha256=digest("different")))
        self.assertFalse(list((self.case / "smoke" / "replays").glob("*/verified.json")))
        self.assertEqual(len(list((self.case / "smoke" / "replays").glob("*/trace.json"))), 2)

    def run_worker(self, smoke):
        plan = dict(smoke=self.plan["smoke"]) if smoke else dict(cal=self.plan["cal"],
                                                              confirm=self.plan["confirm"])
        sampler, learners, tokenizer, valid = self.resources
        self.enterContext(patch.dict(os.environ, GSC_LAYOUT="six", EXP002_PAIR="0,1"))
        self.enterContext(patch.dict(sys.modules, {name: Mock() for name in (
            "torch_npu", "verl", "verl.utils", "verl.utils.activation_offload")}))
        self.enterContext(patch.object(torch, "npu", create=True, device_count=lambda: 2))
        self.enterContext(patch.object(torch, "use_deterministic_algorithms"))
        self.enterContext(patch.object(worker, "_inputs", return_value=(plan, tokenizer, valid)))
        self.enterContext(patch.object(policy, "load", return_value=sampler))
        self.enterContext(patch.object(input12, "load_snapshot", side_effect=learners))
        actual_hash = worker.worker11._policy_hash
        learner_hash = input12.input_manifest()["snapshots"][str(self.seed)]["state"]["bf16_sha256"]
        self.enterContext(patch.object(worker.worker11, "_policy_hash",
                                       side_effect=lambda m: actual_hash(m) if m is sampler else learner_hash))
        self.release = self.enterContext(patch.object(worker.runtime11, "release_sampler"))
        return worker.run(self.root, 0, self.root / "snapshot.pt", smoke=smoke)

    def test_smoke_sink_preserves_rewards_and_forces_a_replay(self):
        rows = self.run_worker(True)
        self.release.assert_called_once_with(self.resources[0])
        self.assertEqual(self.measure.call_count, 2)
        self.assertEqual(rows[0]["rewards"], [0]*8)
        self.assertTrue(rows[0]["smoke_coefficients"])
        self.assertEqual(worker.collect(self.root, self.seed, smoke=True), rows)
        with self.assertRaisesRegex(ValueError, "provenance"):
            worker.collect(self.root, self.seed)

    def test_cutoff_returns_only_verified_rows_and_releases_sampler(self):
        self.assertEqual(worker.collect(self.root, self.seed), [])
        def stop_after_one(*args, **kwargs):
            if self.measure.call_count > 1:
                raise TimeoutError
            return measure(*args, **kwargs)
        self.measure.side_effect = stop_after_one
        with self.assertRaises(TimeoutError):
            self.run_worker(False)
        self.release.assert_called_once()
        with patch.dict(sys.modules, {"torch": None, "transformers": None, "policy": None}):
            rows = worker.collect(self.root, self.seed)
        self.assertEqual([r["index"] for r in rows], [0])
        self.assertFalse((self.case / "finished.json").exists())
        trace = worker.retrieve(self.root / rows[0]["trace_path"])
        trace["outcomes"][0]["text"] = "<answer>1</answer>"
        with self.assertRaisesRegex(ValueError, "token or reward"):
            worker._offline_trace(trace, self.plan["cal"][0][0], self.seed)


if __name__ == "__main__":
    unittest.main()
