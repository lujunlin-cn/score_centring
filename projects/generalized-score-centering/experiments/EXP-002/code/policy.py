"""Full-vocabulary sampling and full-parameter updates for the frozen TIM pilot."""
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import shutil

import numpy as np
import torch
import torch_npu
from transformers import Qwen3_5ForConditionalGeneration

from countdown_data import digest, encode, hash_file, score, stable_seed


SAMPLER = "npu:0"
LEARNER = "npu:1"
VOCAB_SIZE = 248320
GROUP_SIZE = 8
PROMPTS_PER_STEP = 8
RESPONSE_LIMIT = 1024
TOKEN_POLL_INTERVAL = 16
SEEDS = (2026121102, 2026121103, 2026121104)
UPDATES = 64


def valid_token_ids(tokenizer):
    return tokenizer._exp002_valid_ids


def open_model(path, device, *, attn_implementation="eager"):
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
    ).to(device).eval()
    model.model.visual.requires_grad_(False)
    assert model.config.text_config.vocab_size == VOCAB_SIZE
    return model


def text_parameters(model):
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def tensor_hash(tensor):
    array = tensor.detach().contiguous().cpu().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(array)).hexdigest()


def probability_hashes(group):
    if isinstance(group.behavior, list):
        hashes = []
        for lane, length in enumerate(len(tokens) for tokens in group.tokens):
            hasher = hashlib.sha256()
            for row in group.behavior[lane][:length]:
                raw = memoryview(np.ascontiguousarray(row)).cast("B")
                hasher.update(raw)
            hashes.append(hasher.hexdigest())
        return hashes

    lengths = [len(tokens) for tokens in group.tokens]
    packed = torch.cat([group.behavior[:length, lane]
                        for lane, length in enumerate(lengths)], dim=0).contiguous()
    raw = memoryview(packed.detach().cpu().view(torch.uint8).numpy()).cast("B")
    hashes = []
    byte_offset = 0
    bytes_per_row = VOCAB_SIZE * group.behavior.element_size()
    for length in lengths:
        byte_count = length * bytes_per_row
        hashes.append(hashlib.sha256(raw[byte_offset:byte_offset + byte_count]).hexdigest())
        byte_offset += byte_count
    return hashes


@dataclass
class RolloutGroup:
    row: dict
    tokens: list
    behavior: torch.Tensor | list[list[np.ndarray]] | None
    rewards: list
    trace: dict


@torch.no_grad()
def sample_group(model, tokenizer, row, seed, *, device=SAMPLER, limit=RESPONSE_LIMIT,
                 store_behavior=True, count=GROUP_SIZE, eos_stop=True):
    start_ids = torch.tensor(row["input_ids"], dtype=torch.long, device=device)
    inputs = start_ids.expand(count, -1).contiguous()
    eos_ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    eos_ids.discard(None)
    generator = torch.Generator(device=device).manual_seed(seed)
    past = None
    response_buffer = torch.empty((limit, count), dtype=torch.long, device=device)
    response_lengths = torch.zeros(count, dtype=torch.long, device=device)
    finished = torch.zeros(count, dtype=torch.bool, device=device)
    if store_behavior:
        weights = torch.empty((limit, count, VOCAB_SIZE), dtype=torch.float32, device=device)
    for step in range(limit):
        output = model(input_ids=inputs, past_key_values=past, use_cache=True, logits_to_keep=1)
        q = output.logits[:, -1, :].float().softmax(dim=-1)
        # Pass normalized FP32 weights to the sampler and retain these exact rows.
        q = q / q.sum(dim=-1, keepdim=True)
        draws = torch.multinomial(q, num_samples=1, generator=generator)
        if store_behavior:
            weights[step].copy_(q)
        past, inputs = output.past_key_values, draws
        sampled_tokens = draws[:, 0]
        response_buffer[step].copy_(sampled_tokens)
        active = ~finished
        response_lengths += active.to(dtype=torch.long)
        if eos_stop and eos_ids:
            is_eos = torch.zeros_like(finished)
            for eos_id in eos_ids:
                is_eos |= sampled_tokens.eq(eos_id)
            finished |= active & is_eos
        should_check_completion = (step + 1) % TOKEN_POLL_INTERVAL == 0 or step + 1 == limit
        if should_check_completion and torch.all(finished).item():
            break
    token_rows = response_buffer[:step + 1].cpu().tolist()
    lengths = response_lengths.cpu().tolist()
    finished_rows = finished.cpu().tolist()
    tokens = [[token_rows[position][lane] for position in range(lengths[lane])]
              for lane in range(count)]
    weights = weights[:max(lengths)] if store_behavior else None
    normalization_error = None
    if weights is not None:
        row_totals = weights.sum(dim=-1)
        normalization_error = (row_totals - 1).abs().max().item()
        if not math.isfinite(normalization_error) or normalization_error > 2e-6:
            raise RuntimeError(f"Sampler probability normalization failed: {normalization_error}")
    content = [response[:-1] if stopped else response
               for response, stopped in zip(tokens, finished_rows, strict=True)]
    decoded = tokenizer.batch_decode(content, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    rewards = []
    outcomes = []
    response_hashes = []
    vocabulary = valid_token_ids(tokenizer)
    for lane, (response, text) in enumerate(zip(tokens, decoded, strict=True)):
        reward, reason = score(text, row["numbers"], row["target"],
                               invalid_token=any(token not in vocabulary for token in response))
        rewards.append(reward)
        response_hashes.append(digest(encode(response)))
        outcomes.append(dict(tokens=response, text=text, reward=reward, reason=reason,
                             truncated=not finished_rows[lane] and len(response) == limit))
    trace = dict(semantic_id=row["semantic_id"], seed=seed, outcomes=outcomes,
                 prompt_sha256=digest(encode(row["input_ids"])), responses_sha256=response_hashes)
    if normalization_error is not None:
        trace["sampler_max_row_sum_error"] = normalization_error
    return RolloutGroup(row, tokens, weights, rewards, trace)


def source_weights(group, lane, device):
    if isinstance(group.behavior, list):
        weights = torch.from_numpy(np.stack(group.behavior[lane]))
    else:
        weights = group.behavior[:len(group.tokens[lane]), lane].contiguous()
    weights = weights.to(device)
    return weights / weights.sum(dim=-1, keepdim=True)


def sequence_logits(model, prompt, response, device):
    inputs = torch.tensor([prompt + response[:-1]], dtype=torch.long, device=device)
    result = model(input_ids=inputs, use_cache=False, logits_to_keep=len(response))
    logits = result.logits[0].float()
    if logits.shape != (len(response), VOCAB_SIZE):
        raise RuntimeError(f"Unexpected response-logit shape {logits.shape}")
    return logits


def selected_objective(logits, action, behavior=None):
    # Centering logits gives the log-softmax center after normalizing q.
    if behavior is None:
        return logits.log_softmax(dim=-1).gather(1, action[:, None]).flatten()
    return logits.gather(1, action[:, None]).flatten() - (behavior * logits).sum(dim=-1)


class Learner:
    def __init__(self, model_path, arm):
        self.model = open_model(model_path, LEARNER)
        self.arm = arm
        self.named = text_parameters(self.model)
        self.parameters = tuple(self.named.values())
        self.masters = tuple(torch.nn.Parameter(p.detach().float()) for p in self.parameters)
        self.optimizer = torch.optim.AdamW(self.masters, lr=1e-6, weight_decay=0,
                                           foreach=False, fused=False)

    def accumulate(self, group, *, smoke_advantages=None):
        mean = sum(group.rewards) / len(group.rewards)
        advantages = smoke_advantages if smoke_advantages is not None else [r - mean for r in group.rewards]
        for lane, advantage in enumerate(advantages):
            if not advantage:
                continue
            response = group.tokens[lane]
            logits = sequence_logits(self.model, group.row["input_ids"], response, LEARNER)
            action = torch.tensor(response, device=LEARNER)
            weights = source_weights(group, lane, LEARNER) if self.arm == "B" else None
            score_tokens = selected_objective(logits, action, weights)
            loss = -advantage * score_tokens.sum() / (GROUP_SIZE * PROMPTS_PER_STEP)
            gradients = torch.autograd.grad(loss, self.parameters)
            for master, gradient in zip(self.masters, gradients, strict=True):
                if master.grad is None:
                    master.grad = gradient.float()
                else:
                    master.grad.add_(gradient)
            del gradients, loss, score_tokens, logits, weights
        return any(advantages)

    @torch.no_grad()
    def step(self):
        # Explicit zeros preserve AdamW's state transition on homogeneous batches.
        for master in self.masters:
            if master.grad is None:
                master.grad = torch.zeros_like(master)
        norm = torch.nn.utils.clip_grad_norm_(self.masters, 1.0, error_if_nonfinite=True).item()
        old_masters = [master.detach().clone() for master in self.masters]
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        master_changes = torch.zeros((), dtype=torch.long, device=LEARNER)
        bf16_changes = torch.zeros_like(master_changes)
        for p, master, old in zip(self.parameters, self.masters, old_masters, strict=True):
            rounded = master.to(p.dtype)
            master_changes += (master != old).sum()
            bf16_changes += (p != rounded).sum()
            p.copy_(rounded)
        return {"gradient_norm": norm, "master_changes": master_changes.item(),
                "bf16_changes": bf16_changes.item()}

    def state_dict(self):
        return {"master": [p.detach().cpu() for p in self.masters], "optimizer": optimizer_cpu(self.optimizer)}

    @torch.no_grad()
    def restore(self, data):
        for p, master, value in zip(self.parameters, self.masters, data["master"], strict=True):
            master.copy_(value)
            p.copy_(master)
        self.optimizer.load_state_dict(data["optimizer"])


def optimizer_cpu(optimizer):
    state = optimizer.state_dict()
    state["state"] = {idx: {key: value.cpu() if torch.is_tensor(value) else value
                            for key, value in values.items()}
                      for idx, values in state["state"].items()}
    return state


def save_tensor_state(path, value, required_bytes):
    if shutil.disk_usage(path.parent).free < required_bytes:
        raise RuntimeError(f"Insufficient free storage for {path}: estimated {required_bytes} bytes")
    staged = path.with_suffix(".pt.pending")
    with staged.open("xb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(staged, path)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": hash_file(path)}


def save_weights(learner, path):
    size_bytes = sum(p.numel() * p.element_size() for p in learner.parameters)
    return save_tensor_state(path, {name: p.detach().cpu() for name, p in learner.named.items()},
                             size_bytes + 2 ** 24)


@torch.no_grad()
def restore_weights(model, path, expected_sha):
    if hash_file(path) != expected_sha:
        raise RuntimeError(f"Corrupt checkpoint: {path}")
    actual = text_parameters(model)
    stored = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if actual.keys() != stored.keys():
        raise RuntimeError("Checkpoint parameter names differ from the text model")
    for name, parameter in actual.items():
        parameter.copy_(stored[name])
