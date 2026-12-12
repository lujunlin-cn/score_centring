"""Exercise the Base pipeline on a fixed fixture before the formal protocol is frozen."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

import torch
import torch_npu
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration


FILE_IDS = {
    '0.8B': ('dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68',
             'c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c',
             '715f0448b9d38103211f0ad88bbb4d6e4f4be8c9', '1ca6a83e1a122cd074f12a1258d480de42e2e19b'),
    '2B': ('b1485b2fa6dfa1287294f269f5fb618e03d52d7c',
           '928acbf11878c32185bbd863514d191769285065ab9ea14fbfe431303f5fdf2d',
           'd30a15be1bbfd610f58ad80f1fbeb6778f58a80f', '10fd4fbf87dc5e198b28d9e0598c70a9780b72c1'),
}


def emit(stage, **values):
    print(json.dumps({'stage': stage, **values}, allow_nan=False), flush=True)


def verify_bundle(model_dir, size):
    revision, weight_sha, config_oid, index_oid = FILE_IDS[size]
    weights = 'model.safetensors-00001-of-00001.safetensors'
    expected_git = {
        'config.json': config_oid, 'model.safetensors.index.json': index_oid,
        'tokenizer_config.json': '34e1f7a59c40a7a4197ce3dbb242b94dc5bef1dd',
        'merges.txt': 'a494e019ca1502219fd0128658b979e5f05ae8e8',
        'vocab.json': '0aa0ce0658d60ac4a5d609f4eadb0e8e43514176',
        'preprocessor_config.json': '2ea84a437d448ff71b08df68fdd949d5cc4ebb64',
        'video_preprocessor_config.json': '37900b3ff9295e1aa7e211378466356b52e64e55',
    }
    expected_sha = {weights: weight_sha,
                    'tokenizer.json': 'fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927'}
    for name, expected in {**expected_git, **expected_sha}.items():
        path = model_dir / name
        with path.open('rb') as handle:
            if name in expected_git:
                data = handle.read()
                digest = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
                sha256 = hashlib.sha256(data).hexdigest()
            else:
                digest = sha256 = hashlib.file_digest(handle, 'sha256').hexdigest()
        emit('file_hash', file=name, sha256=sha256, identity_match=digest == expected)
        if digest != expected:
            raise ValueError(f'Official revision mismatch: {path}')
    emit('verified_bundle', model=str(model_dir), revision=revision)


def load(path, device):
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation='eager',
    ).to(device).eval()
    model.model.visual.requires_grad_(False)
    return model


def forward(model, tokens, keep, *, cache=False, past=None):
    return model(input_ids=tokens, logits_to_keep=keep, use_cache=cache, past_key_values=past)


def contrast(q, p):
    floor = torch.finfo(q.dtype).tiny
    kl = (q * (q.clamp_min(floor).log() - p.clamp_min(floor).log())).sum(dim=-1)
    return {'max_abs_probability_difference': (q - p).abs().max().item(),
            'mean_kl': kl.mean().item(), 'max_abs_kl': kl.abs().max().item()}


@torch.no_grad()
def compare_paths(sampler, learner, prompt):
    past_q = past_p = None
    sequence = prompt
    input_ids = prompt
    generator = torch.Generator(device='npu:0').manual_seed(20261211)
    same_decode = []
    crossed = []
    normalization = []
    for _ in range(4):
        source = forward(sampler, input_ids, 1, cache=True, past=past_q)
        peer = forward(learner, input_ids.to('npu:1'), 1, cache=True, past=past_p)
        teacher = forward(learner, sequence.to('npu:1'), 1)
        q = source.logits[:, -1].float().softmax(dim=-1)
        p = peer.logits[:, -1].float().softmax(dim=-1)
        p_teacher = teacher.logits[:, -1].float().softmax(dim=-1)
        q_remote = q.to('npu:1')
        if not torch.equal(q_remote.cpu(), q.cpu()):
            raise RuntimeError('Cross-device probability copy changed values')
        same_decode.append(contrast(q_remote, p))
        crossed.append(contrast(q_remote, p_teacher))
        normalization.append(abs(q.sum().item() - 1))
        input_ids = torch.multinomial(q, 1, generator=generator)
        sequence = torch.cat((sequence, input_ids), dim=1)
        past_q, past_p = source.past_key_values, peer.past_key_values
    emit('path_comparison', same_cached_decode=same_decode,
         cached_vs_teacher_forced=crossed, max_abs_normalization_error=max(normalization))
    if max(normalization) > 2e-6:
        raise RuntimeError('Full-vocabulary sampling probabilities failed normalization')
    if max(row['max_abs_probability_difference'] for row in same_decode) > 2e-6:
        raise RuntimeError('Same-path probability check failed at equal weights')
    return sequence


def check_gradient_identity(learner, sequence, parameters):
    tokens = sequence[:, :-1].to('npu:1')
    action = sequence[:, -1:].to('npu:1')
    logits = forward(learner, tokens, 1).logits[0].float()
    q = logits.detach().softmax(dim=-1)
    raw = logits.log_softmax(dim=-1).gather(1, action).sum()
    centered = logits.gather(1, action).sum() - (q * logits).sum()
    first = torch.autograd.grad(raw, parameters, retain_graph=True)
    second = torch.autograd.grad(centered, parameters)
    base = torch.stack([gradient.float().norm().square() for gradient in first]).sum().item()
    difference = torch.stack([(a.float() - b.float()).norm().square()
                              for a, b in zip(first, second, strict=True)]).sum().item()
    relative = math.sqrt(difference / base)
    emit('equal_policy_gradient', gradient_norm=math.sqrt(base), relative_l2=relative)
    if relative > 2e-3:
        raise RuntimeError('Raw and centered gradients differ at equal probabilities')


def check_full_length(sampler, learner, short, parameters, checkpoint_root):
    generator = torch.Generator(device='cpu').manual_seed(20261211)
    # Use ordinary text token IDs from the short fixture. This is a shape test.
    selection = torch.randint(short.numel(), (1536,), generator=generator)
    sequence = short.cpu().flatten()[selection].unsqueeze(0)
    expected_shape = (1, 1024, sampler.config.text_config.vocab_size)
    start = time.monotonic()
    with torch.no_grad():
        source = forward(sampler, sequence[:, :-1].to('npu:0'), 1024).logits
        q = source.float().softmax(dim=-1).to('npu:1')
        del source
    logits = forward(learner, sequence[:, :-1].to('npu:1'), 1024).logits.float()
    if logits.shape != expected_shape or q.shape != expected_shape:
        raise RuntimeError(f'Unexpected q/logit shape: {q.shape}, {logits.shape}')
    with torch.no_grad():
        probability = logits.detach().softmax(dim=-1)
        drift = contrast(q, probability)
        del probability
    tokens = sequence[:, -1024:].to('npu:1')
    centered = logits.gather(-1, tokens.unsqueeze(-1)).sum() - (q * logits).sum()
    gradients = torch.autograd.grad(centered / -1024, parameters)
    del logits, q, centered
    masters = [torch.nn.Parameter(parameter.detach().float()) for parameter in parameters]
    for master, gradient in zip(masters, gradients, strict=True):
        master.grad = gradient.float()
    del gradients
    norm = torch.nn.utils.clip_grad_norm_(masters, 1.0, error_if_nonfinite=True).item()
    optimizer = torch.optim.AdamW(masters, lr=1e-6, weight_decay=0, foreach=False, fused=False)
    optimizer.step()
    changed = torch.zeros((), device='npu:1', dtype=torch.long)
    with torch.no_grad():
        for parameter, master in zip(parameters, masters, strict=True):
            rounded = master.to(parameter.dtype)
            changed += (rounded != parameter).sum()
            parameter.copy_(rounded)
    changed_count = changed.item()
    emit('full_length_adamw', prompt_tokens=512, response_tokens=1024,
         shape=list(expected_shape), gradient_norm=norm, changed_bf16_parameters=changed_count,
         same_teacher_forced=drift, elapsed_seconds=time.monotonic() - start)
    if changed_count == 0:
        raise RuntimeError('AdamW step did not modify any BF16 execution parameter')
    if drift['max_abs_probability_difference'] > 2e-6:
        raise RuntimeError('Same-path full-length probability check failed')
    if checkpoint_root is not None:
        # Round-trip one tensor with its FP32 master and actual AdamW state.
        parameter, master = parameters[0], masters[0]
        snapshot = {'weight': parameter.detach().cpu(), 'master': master.detach().cpu(),
                    'adamw': {key: value.cpu() for key, value in optimizer.state[master].items()}}
        with tempfile.TemporaryDirectory(prefix='exp002-base-smoke-', dir=checkpoint_root) as scratch:
            path = Path(scratch) / 'optimizer_tensor.pt'
            torch.save(snapshot, path)
            restored = torch.load(path, map_location='cpu', weights_only=True)
            equal = all(torch.equal(restored[key], snapshot[key]) for key in ('weight', 'master'))
            equal &= all(torch.equal(restored['adamw'][key], value)
                         for key, value in snapshot['adamw'].items())
            emit('checkpoint_tensor_roundtrip', bytes=path.stat().st_size, equal=equal)
            if not equal:
                raise RuntimeError('Saved checkpoint tensor changed on reload')


def run(args):
    model_dir = args.storage / f'Qwen3.5-{args.model}-Base'
    verify_bundle(model_dir, args.model)
    device_count = torch.npu.device_count()
    emit('runtime', torch=torch.__version__, torch_npu=torch_npu.__version__,
         transformers=transformers.__version__, devices=device_count)
    if device_count != 2:
        raise RuntimeError(f'Expected two visible NPUs, received {device_count}')
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    messages = [{'role': 'user', 'content': 'Use 3, 5 and 7 once each to make 15. Return the arithmetic expression.'}]
    fixture = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                            enable_thinking=False, return_tensors='pt', return_dict=False)
    prompt = fixture.to('npu:0')
    sampler = load(model_dir, 'npu:0').requires_grad_(False)
    learner = load(model_dir, 'npu:1')
    parameters = tuple(p for p in learner.parameters() if p.requires_grad)
    emit('loaded', text_parameters=sum(p.numel() for p in parameters), prompt_tokens=prompt.numel(),
         template_sha256=hashlib.sha256(tokenizer.chat_template.encode()).hexdigest())
    sequence = compare_paths(sampler, learner, prompt)
    check_gradient_identity(learner, sequence, parameters)
    check_full_length(sampler, learner, sequence, parameters, args.checkpoint_root)
    emit('preflight_complete', model=args.model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=FILE_IDS)
    parser.add_argument('--storage', type=Path, default=Path('/root/work/filestorage'))
    parser.add_argument('--checkpoint-root', type=Path)
    run(parser.parse_args())
