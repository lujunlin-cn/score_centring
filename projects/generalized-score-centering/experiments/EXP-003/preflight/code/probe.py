"""Paired BF16 forward-path checks on uploaded Qwen3 Dense checkpoints."""
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import torch
import torch_npu
from transformers import AutoTokenizer, Qwen3ForCausalLM

from vllm_probability_capture import (
    CompactLogprobSequence, ROW_SUM_ATOL, create_engine, create_sampling_params,
    dense_probability_row, validate_sampled_token,
)


WEIGHTS = {
    '0.6B': 'cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba',
    '1.7B': '6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841',
}
QUESTION = 'Use 3, 5 and 7 once each to make 15.'
CONTINUATION = " Let's compute: 3 + 5 = 8."
DEVICE = 'npu:1'
ATOL = 2e-6


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def prompt_ids(tokenizer, question):
    return tokenizer.apply_chat_template(
        [{'role': 'user', 'content': question}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False, return_dict=False,
    )


def generate(engine, prefix, seed, limit, stops, vocab):
    params = create_sampling_params(seed, limit, stops, 1)
    request, = engine.generate([{'prompt_token_ids': prefix}], sampling_params=[params], use_tqdm=False)
    out, = request.outputs
    ids = list(out.token_ids)
    if list(request.prompt_token_ids) != prefix or not ids or len(ids) > limit:
        raise ValueError('Unexpected prompt or output length')
    if out.finish_reason not in ('stop', 'length') or (len(ids) < limit and ids[-1] not in stops):
        raise ValueError('Unexpected stop condition')
    if not isinstance(out.logprobs, CompactLogprobSequence):
        raise ValueError('Full vocabulary capture inactive')
    rows, errors = [], []
    for token, item in zip(ids, out.logprobs, strict=True):
        row, error = dense_probability_row(item, vocab_size=vocab)
        validate_sampled_token(item, row, token)
        rows.append(row)
        errors.append(error)
    return ids, rows, errors


def fixtures(engine, tokenizer, vocab):
    stops = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|im_end|>')})
    prompt = prompt_ids(tokenizer, QUESTION)
    targets = tokenizer.encode(CONTINUATION, add_special_tokens=False)
    sampled, rows, errors, seeds = [], [], [], []
    for i in range(len(targets)):
        seed = 2026121100 + i
        ids, probs, sums = generate(engine, prompt + targets[:i], seed, 1, stops, vocab)
        sampled.extend(ids)
        rows.extend(probs)
        errors.extend(sums)
        seeds.append(seed)
    yield 'fixed', prompt, targets, sampled, seeds, np.stack(rows), errors

    prompt = prompt_ids(tokenizer, QUESTION + ' Return <answer>expression</answer>.')
    seed_key = b'[2026121102,"smoke-group","checkpoint-fixture"]'
    seed = int(hashlib.sha256(seed_key).hexdigest()[:16], 16) & ((1 << 63) - 1)
    ids, rows, errors = generate(engine, prompt, seed, 8, stops, vocab)
    yield 'rollout', prompt, ids, ids, [seed], np.stack(rows), errors


@torch.no_grad()
def hf_paths(model, prompt, ids):
    def forward(tokens, keep, cache=False, past=None):
        inputs = torch.tensor([tokens], dtype=torch.long, device=DEVICE)
        output = model(input_ids=inputs, use_cache=cache, past_key_values=past, logits_to_keep=keep)
        probs = output.logits[0].float().softmax(dim=-1)
        return probs.cpu().numpy(), output.past_key_values

    full, _ = forward(prompt + ids[:-1], len(ids))
    repeat, _ = forward(prompt + ids[:-1], len(ids))
    cached, prefixes = [], []
    past = None
    for i in range(len(ids)):
        step, past = forward(prompt if i == 0 else [ids[i-1]], 1, True, past)
        if past is None:
            raise ValueError('Missing HF cache')
        prefix, _ = forward(prompt + ids[:i], 1)
        cached.append(step[0])
        prefixes.append(prefix[0])
    return dict(full=full, repeat=repeat, cached=np.stack(cached), prefix=np.stack(prefixes))


def compare(paths, ids, primary, vocab):
    sums = {}
    for name, values in paths.items():
        if values.shape != (len(ids), vocab) or not np.isfinite(values).all() or values.min() < 0:
            raise ValueError(f'Invalid {name} tensor')
        sums[name] = float(np.abs(values.sum(axis=1, dtype=np.float64) - 1).max())
        if sums[name] > ROW_SUM_ATOL:
            raise ValueError(f'{name} row error {sums[name]}')
    pairs = [('vllm', 'prefix'), ('vllm', 'full'), ('vllm', 'cached'),
             ('cached', 'prefix'), ('cached', 'full'), ('prefix', 'full'), ('full', 'repeat')]
    rows = []
    for i, token in enumerate(ids):
        differences = {f'{a}_{b}': float(np.abs(paths[a][i] - paths[b][i]).max()) for a, b in pairs}
        q = paths['vllm'][i].astype(np.float64)
        p = paths[primary][i].astype(np.float64)
        q /= q.sum()
        p /= p.sum()
        delta = q - p
        peak = int(np.abs(delta).argmax())
        rows.append(dict(position=i, token=token, max_errors=differences,
                         max_token=peak, q_peak=float(q[peak]), p_peak=float(p[peak]),
                         q_target=float(q[token]), p_target=float(p[token]),
                         q_top=int(q.argmax()), p_top=int(p.argmax()),
                         tv=float(np.abs(delta).sum() / 2),
                         kl=float(np.sum(q * (np.log(q.clip(1e-38)) - np.log(p.clip(1e-38))))),
                         bias_sq=float(np.sum(delta**2)), var_trace=float(1 - np.sum(q**2))))
    maxima = {k: max(row['max_errors'][k] for row in rows) for k in rows[0]['max_errors']}
    gate = 'PASS' if maxima['vllm_' + primary] <= ATOL else 'FAIL'
    return dict(reference=primary, gate=gate, maxima=maxima, row_sum_error=sums, positions=rows)


def main(size):
    started = datetime.now(timezone.utc).isoformat()
    if torch.npu.device_count() != 2:
        raise RuntimeError('Expected two visible NPUs')
    path = Path('/root/work/filestorage') / f'Qwen3-{size}-Base'
    hashes = {f.name: sha256(f) for f in sorted(path.iterdir()) if f.suffix in ('.safetensors', '.json', '.txt')}
    if hashes['model.safetensors'] != WEIGHTS[size]:
        raise ValueError('Unexpected weights')
    config = json.loads((path / 'config.json').read_text())
    if config['architectures'] != ['Qwen3ForCausalLM'] or config['model_type'] != 'qwen3':
        raise ValueError('Expected Qwen3 dense model')
    vocab = config['vocab_size']
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    versions = {key: metadata.version(key) for key in ('vllm', 'vllm-ascend', 'torch', 'torch-npu', 'transformers', 'numpy')}
    print('Loading', path, vocab, versions, flush=True)
    result = dict(model=str(path), hashes=hashes, config=config, versions=versions, started=started,
                  python=sys.version, os=platform.platform(), threshold=ATOL, cases={})
    engine = create_engine(str(path), max_num_seqs=1, max_model_len=1536)
    try:
        cases = list(fixtures(engine, tokenizer, vocab))
    finally:
        engine.llm_engine.engine_core.shutdown()
    for name, prompt, ids, draws, seeds, q, errors in cases:
        result['cases'][name] = dict(prompt=prompt, targets=ids, draws=draws, seeds=seeds,
                                     sampler_errors=errors, q_sha256=hashlib.sha256(q.tobytes()).hexdigest())
        np.save(Path('results') / f'{size}_{name}_vllm.npy', q)
    for backend in ('eager', 'sdpa'):
        model = Qwen3ForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation=backend).to(DEVICE).eval().requires_grad_(False)
        if model.config._attn_implementation != backend:
            raise RuntimeError('Unexpected HF attention implementation')
        for name, prompt, ids, draws, seeds, q, errors in cases:
            paths = hf_paths(model, prompt, ids)
            np.savez(Path('results') / f'{size}_{name}_{backend}.npz', **paths)
            primary = 'prefix' if name == 'fixed' else 'full'
            metrics = compare(dict(vllm=q, **paths), ids, primary, vocab)
            result['cases'][name][backend] = metrics
            print('METRICS', size, backend, name, metrics['gate'], metrics['maxima'], flush=True)
        del model
        torch.npu.empty_cache()
    result['finished'] = datetime.now(timezone.utc).isoformat()
    with (Path('results') / f'{size}.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(sys.argv[1])
