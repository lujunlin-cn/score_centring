"""Compact capture of full-vocabulary vLLM sample log-probabilities."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


VOCAB_SIZE = 248_320
ROW_SUM_ATOL = 2e-6


@dataclass(frozen=True, slots=True)
class CompactLogprobRow:
    token_ids: np.ndarray
    logprobs: np.ndarray


class CompactLogprobSequence(list[CompactLogprobRow]):
    """Rows backed by NumPy buffers instead of per-token Python dictionaries."""


def _cpu_array(value: Any, dtype: np.dtype) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
        if getattr(value, "device", None) is not None and value.device.type != "cpu":
            value = value.cpu()
        value = value.numpy()
    return np.array(value, dtype=dtype, copy=True).reshape(-1)


def capture_sample_logprobs(processor_class: type | None = None) -> None:
    """Replace vLLM's Python-list conversion while preserving sampled logprob."""
    if processor_class is None:
        from vllm.v1.engine.logprobs import LogprobsProcessor

        processor_class = LogprobsProcessor

    if getattr(processor_class, "_exp002_compact_capture", False):
        return

    def update_sample_logprobs(self, logprobs_lists) -> None:
        if logprobs_lists is None:
            return

        token_ids_rows, logprob_rows, _, _ = logprobs_lists
        if not isinstance(self.logprobs, CompactLogprobSequence):
            self.logprobs = CompactLogprobSequence()

        for token_ids, logprobs in zip(token_ids_rows, logprob_rows, strict=True):
            ids = _cpu_array(token_ids, np.dtype(np.uint32))
            values = _cpu_array(logprobs, np.dtype(np.float32))
            if ids.size != values.size or not ids.size:
                raise RuntimeError("vLLM returned mismatched token and logprob row sizes")
            self.logprobs.append(CompactLogprobRow(ids, values))
            self.cumulative_logprob += float(values[0])

    processor_class._update_sample_logprobs = update_sample_logprobs
    processor_class._exp002_compact_capture = True


def dense_probability_row(
    row: CompactLogprobRow,
    vocab_size: int = VOCAB_SIZE,
    row_sum_atol: float = ROW_SUM_ATOL,
) -> tuple[np.ndarray, float]:
    """Reconstruct a normalized dense q row and return its pre-normalization error."""
    token_ids = np.asarray(row.token_ids, dtype=np.int64).reshape(-1)
    logprobs = np.asarray(row.logprobs, dtype=np.float32).reshape(-1)
    if token_ids.size != logprobs.size or token_ids.size not in (vocab_size, vocab_size + 1):
        raise RuntimeError(
            f"Expected {vocab_size} vocabulary entries and at most one sampled-token entry, "
            f"got {token_ids.size}"
        )
    if token_ids.min() < 0 or token_ids.max() >= vocab_size:
        raise RuntimeError("vLLM logprob row contains a token ID outside the vocabulary")

    counts = np.bincount(token_ids, minlength=vocab_size)
    if counts.size != vocab_size or np.any((counts != 1) & (counts != 2)):
        raise RuntimeError("vLLM logprob row does not cover the vocabulary exactly once")
    duplicate_ids = np.flatnonzero(counts == 2)
    if token_ids.size == vocab_size and duplicate_ids.size:
        raise RuntimeError("vLLM returned duplicate vocabulary IDs")
    if token_ids.size == vocab_size + 1 and duplicate_ids.size != 1:
        raise RuntimeError("Expected exactly one sampled-token duplicate in the vLLM row")

    probabilities = np.exp(logprobs, dtype=np.float32)
    if duplicate_ids.size:
        duplicate = int(duplicate_ids[0])
        duplicate_values = probabilities[token_ids == duplicate]
        if not np.isclose(duplicate_values[0], duplicate_values[1], rtol=0.0, atol=row_sum_atol):
            raise RuntimeError("The sampled-token logprob disagrees with its vocabulary entry")

    dense = np.empty(vocab_size, dtype=np.float32)
    dense[token_ids] = probabilities
    total = float(dense.sum(dtype=np.float64))
    error = abs(total - 1.0)
    if not math.isfinite(total) or error > row_sum_atol:
        raise RuntimeError(f"vLLM probability row sum error {error} exceeds {row_sum_atol}")
    dense /= np.float32(total)
    return dense, error


def validate_sampled_token(
    row: CompactLogprobRow,
    dense: np.ndarray,
    sampled_token_id: int,
    atol: float = ROW_SUM_ATOL,
) -> None:
    if int(row.token_ids[0]) != sampled_token_id:
        raise RuntimeError("The first vLLM logprob entry is not the sampled token")
    expected_logprob = math.log(float(dense[sampled_token_id]))
    actual_logprob = float(row.logprobs[0])
    if not math.isclose(expected_logprob, actual_logprob, rel_tol=0.0, abs_tol=atol * 2):
        raise RuntimeError("The sampled token logprob disagrees with the reconstructed q row")


def create_engine(
    model_path: str,
    *,
    max_num_seqs: int,
    max_model_len: int,
    gpu_memory_utilization: float = 0.35,
):
    """Create a vLLM-Ascend engine for the local Qwen3.5 text-only protocol."""
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    os.environ["EXP002_VLLM_CAPTURE"] = "1"
    adapter_dir = str(Path(__file__).resolve().parent)
    python_path = os.environ.get("PYTHONPATH", "")
    if adapter_dir not in python_path.split(os.pathsep):
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (adapter_dir, python_path)))
    capture_sample_logprobs()

    from vllm import LLM

    return LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max(8192, max_model_len),
        max_logprobs=VOCAB_SIZE,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=False,
        disable_log_stats=True,
        enforce_eager=True,
    )


def create_sampling_params(seed: int, max_tokens: int, stop_token_ids: list[int], count: int):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    return SamplingParams(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=max_tokens,
        n=count,
        logprobs=-1,
        flat_logprobs=True,
        detokenize=False,
        include_stop_str_in_output=True,
        output_kind=RequestOutputKind.FINAL_ONLY,
        stop_token_ids=stop_token_ids,
        seed=seed,
    )


class VllmRolloutSampler:
    """Generate complete prompt groups and retain their exact behavior probabilities."""

    def __init__(
        self,
        model_path: str,
        tokenizer,
        *,
        max_num_seqs: int = 16,
        max_model_len: int = 1536,
        gpu_memory_utilization: float = 0.35,
    ):
        self.tokenizer = tokenizer
        self.engine = create_engine(
            model_path,
            max_num_seqs=max_num_seqs,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        self.max_num_seqs = max_num_seqs
        self.vocab_size = VOCAB_SIZE
        self.stop_token_ids = sorted({
            token_id for token_id in (
                tokenizer.eos_token_id,
                tokenizer.convert_tokens_to_ids("<|im_end|>"),
            ) if token_id is not None
        })

    def close(self):
        engine = self.engine
        self.engine = None
        if engine is None:
            return
        llm_engine = getattr(engine, "llm_engine", None)
        engine_core = getattr(llm_engine, "engine_core", None)
        shutdown = getattr(engine_core, "shutdown", None)
        if shutdown is None:
            raise RuntimeError("The vLLM engine does not expose an EngineCore shutdown method")
        shutdown()

    def sample_groups(self, rows, seeds, *, limit: int, count: int = 8):
        from countdown_data import digest, encode, score
        from policy import RolloutGroup

        if not rows or len(rows) != len(seeds):
            raise ValueError("Each rollout prompt must have exactly one seed")
        if len(rows) * count > self.max_num_seqs:
            raise ValueError("Requested rollout batch exceeds max_num_seqs")

        prompts = [{"prompt_token_ids": list(row["input_ids"])} for row in rows]
        sampling_params = [
            create_sampling_params(seed, limit, self.stop_token_ids, count)
            for seed in seeds
        ]
        outputs = self.engine.generate(prompts, sampling_params=sampling_params, use_tqdm=False)
        if len(outputs) != len(rows):
            raise RuntimeError("vLLM returned a different number of prompt groups")

        groups = []
        vocabulary = self.tokenizer._exp002_valid_ids
        for row, seed, request in zip(rows, seeds, outputs, strict=True):
            if len(request.outputs) != count:
                raise RuntimeError("vLLM returned a different number of completions")

            tokens, behavior, rewards, outcomes = [], [], [], []
            response_hashes = []
            max_row_sum_error = 0.0
            for completion in request.outputs:
                response = list(completion.token_ids)
                captured = completion.logprobs
                if not isinstance(captured, CompactLogprobSequence):
                    raise RuntimeError("vLLM worker did not install compact full-vocabulary capture")
                if len(captured) != len(response):
                    raise RuntimeError("vLLM token and probability sequence lengths differ")

                q_rows = []
                for sampled_token, logprob_row in zip(response, captured, strict=True):
                    dense, row_error = dense_probability_row(logprob_row, vocab_size=self.vocab_size)
                    validate_sampled_token(logprob_row, dense, sampled_token)
                    q_rows.append(dense)
                    max_row_sum_error = max(max_row_sum_error, row_error)

                finished = completion.finish_reason == "stop"
                if completion.finish_reason not in ("stop", "length"):
                    raise RuntimeError(f"Unexpected vLLM finish reason: {completion.finish_reason}")
                if finished and (not response or response[-1] not in self.stop_token_ids):
                    raise RuntimeError("vLLM stop reason does not match the sampled stop token")

                content = response[:-1] if finished else response
                text = self.tokenizer.decode(
                    content,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                reward, reason = score(
                    text,
                    row["numbers"],
                    row["target"],
                    invalid_token=any(token not in vocabulary for token in response),
                )
                tokens.append(response)
                behavior.append(q_rows)
                rewards.append(reward)
                response_hash = digest(encode(response))
                response_hashes.append(response_hash)
                outcomes.append(dict(
                    tokens=response,
                    text=text,
                    reward=reward,
                    reason=reason,
                    truncated=not finished and len(response) == limit,
                ))
                captured.clear()

            trace = dict(
                semantic_id=row["semantic_id"],
                seed=seed,
                outcomes=outcomes,
                prompt_sha256=digest(encode(row["input_ids"])),
                responses_sha256=response_hashes,
                sampler_max_row_sum_error=max_row_sum_error,
            )
            groups.append(RolloutGroup(row, tokens, behavior, rewards, trace))
        return groups
