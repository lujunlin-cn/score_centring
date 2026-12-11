"""Exercise the actual shared-zero diagnostic path before the frozen run."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from countdown_data import read_rows, stable_seed
from diagnostics import trajectory
from policy import LEARNER, SAMPLER, open_model, sample_group, text_parameters


def probe(model_path, data):
    sampler = open_model(model_path, SAMPLER).requires_grad_(False)
    learner = open_model(model_path, LEARNER)
    initial = open_model(model_path, LEARNER).requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer._exp002_valid_ids = set(tokenizer.get_vocab().values())
    row = read_rows(data)[0]
    group = sample_group(sampler, tokenizer, row, stable_seed(2026121102, "diagnostic-probe"), limit=8)
    parameters = tuple(text_parameters(learner).values())
    total = [torch.zeros_like(parameter, dtype=torch.float32) for parameter in parameters]
    observed, _ = trajectory(learner, initial, group, 0, parameters, [(0, 1)], None, total)
    print(json.dumps(observed, allow_nan=False), flush=True)
    if observed["same_path_max_probability_change"] != 0 or observed["positions"][0]["policy_parameter_energy"] != 0:
        raise RuntimeError("Shared-zero diagnostic produced a nonzero policy displacement")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    probe(args.model, args.data)
