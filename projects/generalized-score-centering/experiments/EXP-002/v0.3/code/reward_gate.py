"""No-update Countdown preflight. Keep the sampled distributions only through backward."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import time

from build_data import digest, encode, record, rows
from countdown import score
from verify_inputs import MODELS, verify_inputs


def arms(name):
    return ('A', 'B') if name == MODELS[0] else ('A',)


def decode_outcome(tokenizer, valid, response, row):
    if not 1 <= len(response) <= 1024 or any(type(t) is not int or not 0 <= t < 151936 for t in response):
        raise ValueError('Invalid response token sequence')
    eos = tokenizer.eos_token_id
    stopped = response[-1] == eos
    if eos in response[:-1] or (not stopped and len(response) != 1024):
        raise ValueError('Invalid EOS or truncation boundary')
    invalid = any(token not in valid for token in response)
    content = response[:-1] if stopped else response
    text = tokenizer.decode(content, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    reward, reason = score(text, row['numbers'], row['target'], invalid_token=invalid)
    return dict(text=text, tokens=response, invalid_token=invalid, reward=reward, reason=reason,
                truncated=not stopped, token_sha256=digest(encode(response)))


def summarize(name, groups, questions, tokenizer):
    groups = sorted(groups, key=lambda item: item['index'])
    if [g['index'] for g in groups] != list(range(32)):
        raise ValueError('Expected validation groups 0 through 31 once each')
    classes = Counter()
    valid = set(tokenizer.get_vocab().values())
    mixed = 0
    gradients = Counter()
    for group in groups:
        row = questions[group['index']]
        if group['semantic_id'] != row['semantic_id'] or group['model'] != name:
            raise ValueError('Reward group identity mismatch')
        if len(group['outcomes']) != 8 or not 0 <= group['row_error'] <= 2e-6:
            raise ValueError('Missing response or invalid sampling row')
        for field in ('reference', 'proof'):
            if score(row[field], row['numbers'], row['target'])[0] != 1:
                raise ValueError('Reference rejected')
        for item in group['outcomes']:
            actual = decode_outcome(tokenizer, valid, item['tokens'], row)
            if any(item[key] != value for key, value in actual.items()):
                raise ValueError('Reward replay mismatch')
            if not re.fullmatch('[a-f0-9]{64}', item['q_sha256']):
                raise ValueError('Invalid sampling hash')
            classes[item['reason']] += 1
        varied = len({item['reward'] for item in group['outcomes']}) > 1
        if varied:
            mixed += 1
        if group['gradients'] and (not varied or set(group['gradients']) != set(arms(name))):
            raise ValueError('Expected all requested gradients on the same mixed group')
        for arm, norm in group['gradients'].items():
            if arm not in arms(name) or not math.isfinite(norm) or norm <= 0:
                raise ValueError('Invalid gradient')
            gradients[arm] += 1
    correct = classes['correct']
    ok = correct >= 13 and mixed >= 7 and set(gradients) == set(arms(name))
    return dict(model=name, correct=correct, total=256, positive_rate=correct / 256,
                mixed=mixed, mixed_rate=mixed / 32, reasons=classes, gradient_checks=gradients, passed=ok)


def sample_microbatch(sampler, prompt, width, seed, eos):
    from policy import sample, torch
    rng = torch.Generator(device='npu:0').manual_seed(seed)
    inputs = torch.tensor([prompt] * width, device='npu:0')
    done = torch.zeros(width, dtype=torch.bool, device='npu:0')
    tokens, probabilities = [], []
    past = None
    with torch.no_grad():
        for step in range(1024):
            inputs, q, past = sample(sampler, inputs, past, rng)
            tokens.append(inputs)
            probabilities.append(q)
            done |= inputs[:, 0].eq(eos)
            if (step + 1) % 16 == 0 and done.all().item():
                break
    ids = torch.stack(tokens).cpu()
    weights = torch.stack(probabilities).cpu()
    return ids, weights


def generate(sampler, tokenizer, valid, prompt, row, width):
    from policy import seed_for
    outcomes, parts, seeds = [], [], []
    max_error = 0.
    for offset in range(0, 8, width):
        seed = seed_for(2026121102, 'reward', row['semantic_id'], offset)
        seeds.append(seed)
        ids, q = sample_microbatch(sampler, prompt, width, seed, tokenizer.eos_token_id)
        lengths = []
        for lane in range(width):
            response = ids[:, lane, 0].tolist()
            if tokenizer.eos_token_id in response:
                response = response[:response.index(tokenizer.eos_token_id) + 1]
            length = len(response)
            lengths.append(length)
            outcome = decode_outcome(tokenizer, valid, response, row)
            weights = q[:length, lane].contiguous()
            error = (weights.double().sum(-1) - 1).abs().max().item()
            if not 0 <= error <= 2e-6 or weights.min().item() < 0 or (weights.gather(1, ids[:length, lane]) <= 0).any():
                raise ValueError('Invalid multinomial distribution')
            max_error = max(max_error, error)
            outcome['q_sha256'] = hashlib.sha256(memoryview(weights.numpy()).cast('B')).hexdigest()
            outcomes.append(outcome)
        parts.append((ids[:max(lengths)], q[:max(lengths)], lengths))
    return outcomes, parts, seeds, max_error


def accumulate_group(learner, prompt, parts, rewards, arm, accumulated):
    from objective import replay
    from policy import torch
    advantage = torch.tensor(rewards, dtype=torch.float32, device='npu:1')
    advantage -= advantage.mean()
    start = 0
    for ids, q, lengths in parts:
        learner.zero_grad(set_to_none=True)
        width = len(lengths)
        inputs = torch.tensor([prompt] * width, device='npu:1')
        mask = torch.arange(len(ids), device='npu:1')[:, None] < torch.tensor(lengths, device='npu:1')
        factors = mask * advantage[start:start + width]
        loss = replay(learner, inputs, ids.to('npu:1'), q.to('npu:1'), factors, arm)
        loss.backward()
        for key, parameter in learner.named_parameters():
            if parameter.grad is None or not parameter.requires_grad:
                raise RuntimeError(f'Missing gradient for {key}')
            if key not in accumulated:
                accumulated[key] = parameter.grad.detach().float()
            else:
                accumulated[key].add_(parameter.grad)
            parameter.grad = None
        del loss
        start += width
    if start != 8 or len(rewards) != 8:
        raise ValueError('Incomplete prompt group')


def check_gradients(learner, prompt, parts, rewards, name):
    from policy import torch
    norms = {}
    for arm in arms(name):
        accumulated = {}
        accumulate_group(learner, prompt, parts, rewards, arm, accumulated)
        norm = torch.stack([value.norm() for value in accumulated.values()]).norm().item()
        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError(f'Invalid accumulated gradient for {arm}')
        norms[arm] = norm
        del accumulated
    learner.zero_grad(set_to_none=True)
    return norms


def run(name, start, width, output):
    from policy import DATA, load, torch
    from transformers import AutoTokenizer
    verify_inputs(DATA)
    output.mkdir()
    info = json.loads((DATA / 'weights.json').read_text())[name]
    tokenizer = AutoTokenizer.from_pretrained(info['path'], local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    if tokenizer.eos_token_id != json.loads((DATA / f'{name}.json').read_text())['eos']:
        raise ValueError('Changed EOS token')
    questions = rows(DATA / 'validation.jsonl')
    prompts = rows(DATA / f'{name}_validation.jsonl')
    sampler, learner = load(name, 0), load(name, 1)
    checked = False
    for index in range(start, start + 16):
        row, prompt = questions[index], prompts[index]
        before = time.monotonic()
        outcomes, parts, seeds, error = generate(sampler, tokenizer, valid, prompt, row, width)
        rewards = [item['reward'] for item in outcomes]
        group = dict(index=index, model=name, semantic_id=row['semantic_id'], prompt=prompt, seeds=seeds,
                     outcomes=outcomes, row_error=error, gradients={}, batch=width)
        if not checked and len(set(rewards)) > 1:
            record(output / f'group_{index:02d}_before_backward.json', group)
            group['gradients'] = check_gradients(learner, prompt, parts, rewards, name)
            checked = True
        del parts
        group.update(elapsed_s=time.monotonic()-before, peak_bytes=[torch.npu.max_memory_allocated(i) for i in (0, 1)])
        record(output / f'group_{index:02d}.json', group)
        print(name, index, 'correct', rewards.count(1), 'seconds', group['elapsed_s'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('start', type=int, choices=(0, 16))
    parser.add_argument('width', type=int, choices=(1, 2, 4, 8))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.model, args.start, args.width, args.output)
