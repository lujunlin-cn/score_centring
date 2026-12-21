"""Exercise checkpoint transactions with four tiny, independent CPU shards."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import state14 as state
from inputs14 import train_keys


def _traces(step):
    groups = []
    for index in range(8):
        position = (step - 1) * 8 + index
        sid = state.digest(["fixture", position])
        keys = train_keys(2026121401, sid)
        streams = []
        for key in keys:
            initial = key.to_bytes(8, "little").hex()
            streams.append(dict(start=initial + "00" * 8,
                                end=initial + (192).to_bytes(8, "little").hex(),
                                seed=key, device="npu:0", draws=16))
        groups.append(dict(step=step, position=position, width=2, semantic_id=sid,
                           seeds=keys, rng=dict(streams=streams),
                           normalization=[dict(lengths=[2, 10]) for _ in keys]))
    return groups


def _shards():
    result = {}
    for rank in range(4):
        master = {f"stage{rank}.weight": torch.nn.Parameter(
            torch.full((2, 2), rank + 1.00001, dtype=torch.float32))}
        optimizer = torch.optim.SGD(master.values(), lr=0.01, momentum=0,
                                    weight_decay=0, foreach=False)
        result[rank] = master, optimizer
    return result


def _step(shards, step):
    for master, optimizer in shards.values():
        for param in master.values():
            param.grad = torch.full_like(param, step / 1000)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)


class State14Test(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        layout = [[(f"stage{rank}.weight", (2, 2))] for rank in range(4)]
        spec = dict(parameters=16, tensors=4, layout_sha256=state.digest(layout),
                    shards=[dict(start=4*r, stop=4*r+4, tensors=1) for r in range(4)])
        self.enterContext(patch.object(state, "_expected_layout", return_value=spec))
        self.folder = self.root / "step_01"
        self.shards = _shards()
        self.args = ("a" * 64, 1, ["b" * 64], _traces(1))

    def save(self):
        return state.save_checkpoint(self.folder, self.shards, *self.args)

    def load(self):
        return state.load_checkpoint(self.folder, *self.args)

    def test_resumed_step_9_preserves_sub_bf16_updates(self):
        continuous = _shards()
        resumed = self.shards
        history = []
        saved_args = None
        step_one_expected = None
        for step in range(1, 10):
            _step(continuous, step)
            _step(resumed, step)
            history.append(state.digest(["step", step]))
            if step in (1, 8):
                folder = self.root / f"step_{step:02d}"
                args = ("a" * 64, step, list(history), _traces(step))
                receipt = state.save_checkpoint(folder, resumed, *args)
                self.assertEqual(len(receipt["rng_streams"]), 32)
                self.assertEqual(receipt["history"], history)
                resumed = state.load_checkpoint(folder, *args)
                if step == 1:
                    saved_args = args
                    step_one_expected = continuous[0][0]["stage0.weight"].detach().clone()
        for rank in range(4):
            master, optimizer = resumed[rank]
            value = master[f"stage{rank}.weight"]
            self.assertIsInstance(value, torch.nn.Parameter)
            self.assertIs(value, optimizer.param_groups[0]["params"][0])
            self.assertEqual(value.dtype, torch.float32)
            self.assertTrue(torch.equal(value, continuous[rank][0][f"stage{rank}.weight"]))
            self.assertFalse(torch.equal(value, value.bfloat16().float()))
        self.assertIsNotNone(saved_args)
        step_one = state.load_checkpoint(self.root / "step_01", *saved_args)
        self.assertTrue(torch.equal(step_one[0][0]["stage0.weight"],
                                    step_one_expected))

    def test_archived_npu_stream_format(self):
        # The archived 1.7B engineering run used the same keyed runtime11 sampler.
        base = ROOT.parent / "engineering/ascend-pair/runs/20261216/six17a-s0"
        traces = [json.loads((base / f"group_{idx}.json").read_bytes()) for idx in range(8)]
        seed, states = state._stream_states(traces, 1)
        self.assertEqual(seed, 2026121401)
        self.assertEqual(states, [s["end"] for t in traces for s in t["rng"]["streams"]])

    def test_rejects_wrong_history_or_trace(self):
        self.save()
        identity, step, history, traces = self.args
        with self.assertRaises(ValueError):
            state.load_checkpoint(self.folder, "c" * 64, step, history, traces)
        with self.assertRaises(ValueError):
            state.load_checkpoint(self.folder, identity, step, ["d" * 64], traces)
        traces[7]["prompt"] = [123]
        with self.assertRaises(ValueError):
            self.load()

    def test_rejects_invalid_sampler_state(self):
        for field, value in (("start", "00" * 16), ("end", "f" * 64),
                             ("seed", 0), ("draws", 32), ("device", "npu:1")):
            with self.subTest(field=field):
                traces = _traces(1)
                traces[-1]["rng"]["streams"][-1][field] = value
                with self.assertRaises(ValueError):
                    state.save_checkpoint(self.folder, self.shards, *self.args[:3], traces)
        self.args[-1][0]["rng"]["streams"].pop()
        with self.assertRaises(ValueError):
            self.save()

    def test_rejects_non_milestone(self):
        with self.assertRaises(ValueError):
            state.save_checkpoint(self.root / "step_02", self.shards, "a" * 64, 2,
                                  ["b" * 64] * 2, _traces(2))

    def test_interrupted_write_is_invisible_and_retryable(self):
        original = state.learner_state.save_rank

        def interrupt(directory, arm, rank, *args, **kwargs):
            if rank == 2:
                raise OSError("Injected I/O interruption")
            return original(directory, arm, rank, *args, **kwargs)

        with patch.object(state.learner_state, "save_rank", side_effect=interrupt):
            with self.assertRaises(OSError):
                self.save()
        self.assertFalse(self.folder.exists())
        self.save()
        self.load()
        with self.assertRaises(FileExistsError):
            self.save()

    def test_rejects_independent_tampering(self):
        self.save()
        for name in ("A_002.pt", "binding.json", "seal.json", "checkpoint.json", "extra"):
            with self.subTest(name=name):
                file = self.folder / name
                raw = file.read_bytes() if file.exists() else b""
                file.write_bytes(raw + b"tamper")
                with self.assertRaises(ValueError):
                    self.load()
                file.unlink()
                if raw:
                    file.write_bytes(raw)

    def test_rejects_invalid_state_even_when_file_is_rehashed(self):
        self.save()
        path = self.folder / "A_001.pt"
        original = path.read_bytes()
        for field in ("layout", "shape", "optimizer", "nonfinite", "rng", "binding", "rank"):
            with self.subTest(field=field):
                path.write_bytes(original)
                payload = torch.load(path, map_location="cpu", weights_only=True)
                if field == "layout":
                    payload["master"] = {"stage0.weight": payload["master"]["stage1.weight"]}
                elif field == "shape":
                    payload["master"]["stage1.weight"] = payload["master"]["stage1.weight"].view(4)
                elif field == "optimizer":
                    payload["optimizer"]["param_groups"][0]["maximize"] = True
                elif field == "nonfinite":
                    payload["master"]["stage1.weight"][0, 0] = float("nan")
                elif field == "rng":
                    payload["rng_state"][0] = "f" * 32
                elif field == "binding":
                    payload["binding"] = "f" * 64
                elif field == "rank":
                    payload["rank"] = 2
                torch.save(payload, path)
                receipt = state.read(self.folder / "checkpoint.json")
                receipt["files"][1].update(bytes=path.stat().st_size, sha256=state.file_hash(path))
                (self.folder / "checkpoint.json").write_bytes(state.encoded(receipt))
                (self.folder / "seal.json").write_bytes(state.encoded(state.digest(receipt)))
                with self.assertRaises(ValueError):
                    self.load()

    def test_rejects_invalid_optimizer_before_save(self):
        self.shards[2][1].param_groups[0]["foreach"] = True
        with self.assertRaises(ValueError):
            self.save()
        self.assertFalse(self.folder.exists())


if __name__ == "__main__":
    unittest.main()
