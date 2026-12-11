import math
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))

from vllm_probability_capture import (
    CompactLogprobRow,
    CompactLogprobSequence,
    VllmRolloutSampler,
    capture_sample_logprobs,
    create_sampling_params,
    dense_probability_row,
    validate_sampled_token,
)


class VllmProbabilityCaptureTests(unittest.TestCase):
    def test_reconstructs_dense_row_with_sampled_token_duplicate(self):
        row = CompactLogprobRow(
            token_ids=np.array([1, 0, 2, 1], dtype=np.uint32),
            logprobs=np.log(np.array([0.2, 0.3, 0.5, 0.2], dtype=np.float32)),
        )

        dense, error = dense_probability_row(row, vocab_size=3)

        np.testing.assert_allclose(dense, [0.3, 0.2, 0.5], rtol=0, atol=1e-7)
        self.assertLessEqual(error, 2e-6)
        validate_sampled_token(row, dense, sampled_token_id=1)

    def test_rejects_missing_vocabulary_entry(self):
        row = CompactLogprobRow(
            token_ids=np.array([0, 0, 2], dtype=np.uint32),
            logprobs=np.log(np.array([0.25, 0.25, 0.5], dtype=np.float32)),
        )

        with self.assertRaisesRegex(RuntimeError, "cover the vocabulary"):
            dense_probability_row(row, vocab_size=3)

    def test_rejects_probability_row_outside_tolerance(self):
        row = CompactLogprobRow(
            token_ids=np.array([0, 1, 2], dtype=np.uint32),
            logprobs=np.log(np.array([0.3, 0.3, 0.3], dtype=np.float32)),
        )

        with self.assertRaisesRegex(RuntimeError, "row sum error"):
            dense_probability_row(row, vocab_size=3)

    def test_capture_patch_keeps_numpy_rows_and_sampled_logprob(self):
        class Processor:
            _exp002_compact_capture = False

            def __init__(self):
                self.logprobs = []
                self.cumulative_logprob = 0.0

        class Output:
            new_logprobs = (
                [np.array([2, 0, 1], dtype=np.int64)],
                [np.log(np.array([0.5, 0.25, 0.25], dtype=np.float32))],
                [np.array([1, 2, 3], dtype=np.int64)],
                None,
            )

        capture_sample_logprobs(Processor)
        processor = Processor()
        processor._update_sample_logprobs(Output.new_logprobs)

        self.assertEqual(len(processor.logprobs), 1)
        self.assertIsInstance(processor.logprobs[0].token_ids, np.ndarray)
        self.assertAlmostEqual(processor.cumulative_logprob, math.log(0.5), places=6)

    def test_rollout_materializes_tokens_and_behavior_probabilities(self):
        class Tokenizer:
            eos_token_id = 99
            _exp002_valid_ids = {0, 1, 2, 3}

            @staticmethod
            def convert_tokens_to_ids(_token):
                return 100

            @staticmethod
            def decode(_tokens, **_kwargs):
                return "no answer"

        class Completion:
            def __init__(self, token_ids):
                self.token_ids = token_ids
                self.finish_reason = "length"
                q = np.array([0.1, 0.4, 0.2, 0.3], dtype=np.float32)
                rows = []
                for token in token_ids:
                    ids = np.array([token, *[item for item in range(4) if item != token]], dtype=np.uint32)
                    rows.append(CompactLogprobRow(ids, np.log(q[ids])))
                self.logprobs = CompactLogprobSequence(rows)

        class Engine:
            @staticmethod
            def generate(prompts, sampling_params, use_tqdm):
                return [SimpleNamespace(outputs=[Completion([1, 2]), Completion([2, 1])])]

        class RolloutGroupStub:
            def __init__(self, row, tokens, behavior, rewards, trace):
                self.row = row
                self.tokens = tokens
                self.behavior = behavior
                self.rewards = rewards
                self.trace = trace

        tokenizer = Tokenizer()
        sampler = object.__new__(VllmRolloutSampler)
        sampler.tokenizer = tokenizer
        sampler.engine = Engine()
        sampler.max_num_seqs = 2
        sampler.vocab_size = 4
        sampler.stop_token_ids = [99, 100]
        row = {"semantic_id": "fixture", "input_ids": [7], "numbers": [1, 2], "target": 3}

        with patch.dict(sys.modules, {"policy": SimpleNamespace(RolloutGroup=RolloutGroupStub)}), \
             patch("vllm_probability_capture.create_sampling_params", return_value=object()):
            (group,) = sampler.sample_groups([row], [17], limit=2, count=2)

        self.assertEqual(group.tokens, [[1, 2], [2, 1]])
        self.assertEqual(len(group.behavior), 2)
        np.testing.assert_allclose(group.behavior[0][0], [0.1, 0.4, 0.2, 0.3], rtol=0, atol=1e-7)
        self.assertLessEqual(group.trace["sampler_max_row_sum_error"], 2e-6)
        self.assertTrue(all(item["truncated"] for item in group.trace["outcomes"]))

    def test_sampling_parameters_keep_stop_token_and_disable_filtering(self):
        class SamplingParams:
            def __init__(self, **kwargs):
                self.values = kwargs

        vllm = ModuleType("vllm")
        vllm.SamplingParams = SamplingParams
        sampling_params_module = ModuleType("vllm.sampling_params")
        sampling_params_module.RequestOutputKind = SimpleNamespace(FINAL_ONLY="final")

        with patch.dict(sys.modules, {
            "vllm": vllm,
            "vllm.sampling_params": sampling_params_module,
        }):
            params = create_sampling_params(9, 64, [99, 100], count=8)

        self.assertEqual(params.values["top_p"], 1.0)
        self.assertEqual(params.values["top_k"], -1)
        self.assertEqual(params.values["n"], 8)
        self.assertEqual(params.values["logprobs"], -1)
        self.assertTrue(params.values["include_stop_str_in_output"])

    def test_close_shuts_down_engine_once(self):
        class EngineCore:
            shutdown_calls = 0

            def shutdown(self):
                self.shutdown_calls += 1

        sampler = object.__new__(VllmRolloutSampler)
        core = EngineCore()
        sampler.engine = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=core))

        sampler.close()
        sampler.close()

        self.assertEqual(core.shutdown_calls, 1)
        self.assertIsNone(sampler.engine)


if __name__ == "__main__":
    unittest.main()
