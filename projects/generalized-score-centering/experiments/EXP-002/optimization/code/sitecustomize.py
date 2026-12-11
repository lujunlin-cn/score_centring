"""Install compact logprob capture in vLLM's spawned engine process."""

import os


if os.environ.get("EXP002_VLLM_CAPTURE") == "1":
    from vllm_probability_capture import capture_sample_logprobs

    capture_sample_logprobs()
