"""CPU regression fixtures for the EXP-002 v1.5 R5 runner.

The fixture deliberately uses several different author-train rows.  It does
not load Qwen3 or call an NPU.  The tests exercise the R5 receipt boundaries
and the process supervisor while replacing the expensive learner operations
with deterministic CPU values.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
EXP2 = HERE.parents[2]
ARM = EXP2 / "v1.4" / "engineering" / "arm17"
PAIR = EXP2.parent / "EXP-003" / "engineering" / "ascend-pair"
ENG3 = EXP2.parent / "EXP-003" / "engineering"
sys.path[:0] = [str(HERE), str(ARM), str(PAIR), str(ENG3), str(EXP2 / "v1.1" / "code"),
               str(EXP2 / "v0.6" / "code"), str(EXP2 / "v0.6" / "engineering")]


def _runtime_digest(value):
    from runtime11 import digest

    return digest(value)


def _rows(count: int = 8) -> list[dict]:
    """Read distinct real author-train rows from the frozen archive."""
    archive = EXP2 / "v0.5" / "logs" / "dataset.tar.gz"
    with tarfile.open(archive, "r:gz") as bundle:
        stream = bundle.extractfile("author_train.jsonl")
        if stream is None:
            raise AssertionError("author_train.jsonl is absent from frozen dataset archive")
        values = [json.loads(line) for line in stream]
    selected = values[:count]
    ids = [row["semantic_id"] for row in selected]
    if len(ids) != len(set(ids)) or len(ids) != count:
        raise AssertionError("fixture requires distinct semantic IDs")
    return selected


def _entries(count: int = 8) -> list[tuple[dict, list[dict]]]:
    from interfaces import messages

    rows = _rows(count)
    return [(row, messages("D", row)) for row in rows]


def _keys(seed: int, semantic_id: str) -> list[int]:
    return [
        int(_runtime_digest(["v1.0", seed, "train", semantic_id, offset])[:16], 16)
        & ((1 << 63) - 1)
        for offset in range(0, 8, 2)
    ]


def _trace(row: dict, prompt: list[dict], seed: int, position: int, *, mixed: bool = True) -> dict:
    """Build a complete, deterministic CPU-side trajectory receipt.

    The token IDs are a local fixture and are explicitly not model output.
    All fields that bind a trajectory to its question, prompt, sampling
    domain, q receipt, and token denominator are retained.
    """
    from interfaces import advantages

    outcomes = []
    lengths = []
    for lane in range(8):
        length = 2 + ((position + lane) % 2)
        # Keep EOS in the fixture and vary tokens between lanes and questions.
        tokens = [1 + (position * 8 + lane) % 1000] * (length - 1) + [151645]
        reward = int(mixed and lane >= 4)
        if not mixed:
            reward = 0
        q_sha = _runtime_digest(["r5-cpu-q", seed, row["semantic_id"], position, lane])
        outcomes.append(
            dict(
                tokens=tokens,
                token_sha256=_runtime_digest(tokens),
                q_sha256=q_sha,
                reward=reward,
                reason="correct" if reward else "math",
                detail="correct" if reward else "value",
                text="<answer>1</answer>",
                truncated=False,
                invalid_token=False,
            )
        )
        lengths.append(length)

    rewards = [item["reward"] for item in outcomes]
    streams = []
    normalization = []
    for stream_index in range(4):
        active = lengths[stream_index * 2:stream_index * 2 + 2]
        start = f"{position + stream_index + 1:02x}"
        end = f"{position + stream_index + 17:02x}"
        streams.append(
            dict(
                seed=_keys(seed, row["semantic_id"])[stream_index],
                device="npu:0",
                start=start,
                end=end,
                draws=16 * ((max(active) + 15) // 16),
            )
        )
        normalization.append(
            dict(
                lengths=active,
                shape=[max(active), 2, 151936],
                effective_sha256=_runtime_digest(["effective", position, stream_index]),
                raw_sha256=_runtime_digest(["raw", position, stream_index]),
                normalization_error=[[0.0, 0.0] for _ in range(max(active))],
            )
        )

    return dict(
        step=1 + position // 8,
        position=position,
        semantic_id=row["semantic_id"],
        question=row,
        prompt=prompt,
        seeds=_keys(seed, row["semantic_id"]),
        width=2,
        row_error=0.0,
        outcomes=outcomes,
        rewards=rewards,
        advantages=advantages(rewards),
        valid_tokens=sum(lengths),
        q_sha256=_runtime_digest([item["q_sha256"] for item in outcomes]),
        normalization=normalization,
        rng=dict(streams=streams),
    )


def _record(entries: list[tuple[dict, list[dict]]], seed: int, *, step: int = 1) -> dict:
    groups = [
        _trace(row, prompt, seed, (step - 1) * 8 + index)
        for index, (row, prompt) in enumerate(entries)
    ]
    rewards = [reward for group in groups for reward in group["rewards"]]
    mixed = sum(len(set(group["rewards"])) > 1 for group in groups)
    valid_tokens = sum(group["valid_tokens"] for group in groups)
    stats = dict(
        correct=sum(rewards),
        mixed_groups=mixed,
        empty_streak=0,
        valid_tokens=valid_tokens,
        positive_rate=sum(rewards) / 64,
        collapse_rate=0.0,
        q_sha256=_runtime_digest([group["q_sha256"] for group in groups]),
    )
    update = dict(
        valid_tokens=valid_tokens,
        norm=1.0,
        clipped=False,
        post_clip_norm=1.0,
        delta_l2=1.0,
        bf16_changes=1,
        state=dict(
            master_sha256="1" * 64,
            bf16_sha256="2" * 64,
            optimizer_sha256="3" * 64,
        ),
    )
    return dict(
        seed=seed,
        step=step,
        groups=groups,
        stats=stats,
        timing=[dict(position=group["position"], trace_sha256=_runtime_digest(group))
                for group in groups],
        updates={"A": dict(arm="A", grad_sha256="4" * 64, update=update)},
    )


class R5CpuFixtureTests(unittest.TestCase):
    seed = 2026121401

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _r5(self):
        try:
            import r5
        except ModuleNotFoundError as error:
            self.fail(f"R5 implementation is required before CPU fixtures can run: {error}")
        return r5

    def test_fixture_uses_distinct_real_questions_and_domains(self):
        entries = _entries()
        ids = [question["semantic_id"] for question, _ in entries]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertGreater(len({json.dumps(prompt, sort_keys=True) for _, prompt in entries}), 1)
        keys = [_keys(self.seed, semantic_id) for semantic_id in ids]
        self.assertEqual(len({tuple(item) for item in keys}), len(keys))
        self.assertNotEqual(ids[0], "c298e763907d74b338ff2052e76187485454529a6274454c3971f7d9f3283296")

    def test_audit_step_binds_question_prompt_and_random_domain(self):
        r5 = self._r5()
        entries = _entries()
        record = _record(entries, self.seed)
        signature = r5.audit_step(record, self.seed, 1, entries, 0)
        self.assertEqual(signature["stats"], record["stats"])

        tampered = json.loads(json.dumps(record))
        tampered["groups"][0]["semantic_id"] = tampered["groups"][1]["semantic_id"]
        with self.assertRaises((ValueError, KeyError)):
            r5.audit_step(tampered, self.seed, 1, entries, 0)

        tampered = json.loads(json.dumps(record))
        tampered["groups"][0]["seeds"][0] ^= 1
        with self.assertRaises((ValueError, KeyError)):
            r5.audit_step(tampered, self.seed, 1, entries, 0)

    def test_restore_step_rejects_changed_trace_before_parameter_use(self):
        r5 = self._r5()
        entries = _entries()
        record = _record(entries, self.seed)
        folder = self.root / "step-000001"
        folder.mkdir()
        (folder / "trace.json").write_text(json.dumps(record), encoding="utf-8")
        (folder / "seal.json").write_text(json.dumps({"sealed": True}), encoding="utf-8")

        class Learner:
            pass

        def draw(position):
            group = record["groups"][position]
            return group, None, _runtime_digest(group)

        # resume is patched only to isolate CPU recovery from 1.7B weights.
        with patch.object(r5, "resume", return_value=0) as resumed:
            streak, proof, timing = r5.restore_step(Learner(), folder, draw, self.seed)
        self.assertEqual(streak, 0)
        self.assertEqual(proof["replayed_groups"], 8)
        self.assertIn("replay_s", timing)
        resumed.assert_called_once()

        changed = json.loads((folder / "trace.json").read_text(encoding="utf-8"))
        changed["groups"][3]["semantic_id"] = changed["groups"][2]["semantic_id"]
        (folder / "trace.json").write_text(json.dumps(changed), encoding="utf-8")
        with patch.object(r5, "resume", return_value=0):
            with self.assertRaises((ValueError, KeyError)):
                r5.restore_step(Learner(), folder, draw, self.seed)

    def test_error_child_terminates_all_sibling_process_groups(self):
        # This is the exact supervisor contract used by R5.  The first worker
        # remains alive while the second exits nonzero, and both process groups
        # must receive termination signals.
        import six17

        class FakeProcess:
            next_pid = 4100

            def __init__(self, code):
                self.pid = FakeProcess.next_pid
                FakeProcess.next_pid += 1
                self.code = code
                self.waited = []

            def poll(self):
                return self.code

            def wait(self, timeout=None):
                self.waited.append(timeout)
                return self.code

        workers = [FakeProcess(None), FakeProcess(7)]
        calls = []

        def popen(*args, **kwargs):
            worker = workers.pop(0)
            created.append(worker)
            return worker

        def killpg(pid, signal):
            calls.append((pid, signal))

        created = []
        with patch.object(six17.subprocess, "Popen", side_effect=popen), \
             patch.object(six17.subprocess, "run", return_value=type("Status", (), {"stdout": "", "returncode": 0})()), \
             patch.object(six17.os, "killpg", side_effect=killpg, create=True), \
             patch.object(six17.signal, "SIGKILL", 9, create=True), \
             patch.object(six17.time, "sleep", return_value=None):
            with self.assertRaises(RuntimeError):
                six17.phase(self.root, "failure", [("0", "1"), ("2", "3")],
                            [("worker.py",), ("worker.py",)])
        self.assertEqual({pid for pid, _ in calls}, {worker.pid for worker in created})
        self.assertGreaterEqual(len(calls), 2)

    def test_cross_process_recover_and_32_step_retention(self):
        # Use the exact single-arm storage class with a four-parameter smoke
        # policy.  This exercises atomic publication, head recovery, and the
        # real 16/31/32 retention rule without loading 1.7B.
        import torch
        from paired_step import save
        from recovery_gate import TrialLearner
        from state17 import ArmPolicy, ArmStore

        policy = ArmPolicy("1.7B", "smoke-r5", self.seed, "a" * 64, (16, 32), 1, 4, 0)
        store = ArmStore(self.root, policy)
        learner = TrialLearner(torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16))
        groups = [dict(rng=dict(streams=[dict(end=f"{i + 1:02x}") for i in range(4)]))
                  for _ in range(8)]
        for step in range(1, 33):
            payload = dict(step=step, groups=groups, stats=dict(empty_streak=0),
                           updates={"A": dict(update=dict(step=step))})
            with store.stage(step, payload) as staging:
                self.assertEqual(save(learner, "A", staging, groups), 4)
        self.assertEqual(store.recover(), store.folder(32))
        self.assertEqual(
            [step for step in range(1, 33) if (store.folder(step) / "A_000.pt").exists()],
            [16, 31, 32],
        )

        marker = self.root / "cross_process_marker.json"
        helper = self.root / "recover_helper.py"
        helper.write_text(textwrap.dedent(f"""
            import json
            import sys
            from pathlib import Path
            sys.path[:0] = [{str(HERE)!r}, {str(ARM)!r}, {str(ENG3)!r},
                            {str(EXP2 / "v0.6" / "engineering")!r}]
            from state17 import ArmPolicy, ArmStore
            policy = ArmPolicy("1.7B", "smoke-r5", {self.seed}, "a" * 64, (16, 32), 1, 4, 0)
            store = ArmStore(Path({str(self.root)!r}), policy)
            recovered = store.recover()
            Path({str(marker)!r}).write_text(json.dumps({{'recovered': None if recovered is None else str(recovered)}}))
        """), encoding="utf-8")
        result = subprocess.run([sys.executable, "-B", str(helper)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(value["recovered"], str(store.folder(32)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
