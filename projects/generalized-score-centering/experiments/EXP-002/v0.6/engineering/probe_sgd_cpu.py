"""CPU-only comparison of TrialLearner.step with bounded BF16 change counts.

    python3 -Bu probe_sgd_cpu.py --model 0.6B --output cpu-step.json

All model and gradient inputs are synthetic. The default subset contains a
4096-row embedding and one layer. --full reproduces all 310 tensor shapes and
requires about 14 GB (small) or 36 GB (large) of free host memory. The timings
include CPU gradient copies and CPU projection. They exclude NPU transfers.
"""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter

if __name__ == '__main__':
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'

import numpy as np
import torch

LOCAL = Path(__file__).resolve().parents[1] / 'code'
RELEASE = Path('/root/work/hajimi2026/releases/gsc06-formal-2210709/code')
sys.path.insert(0, str(LOCAL if (LOCAL / 'recovery_gate.py').is_file() else RELEASE))
import recovery_gate
from build_data import sha
from recovery_gate import TrialLearner, tensor_digest


TILE = 1 << 20
PARAMETERS = {'0.6B': 596049920, '1.7B': 1720574976}


def changes(original, updated, dtype, tile=TILE):
    """Keep PyTorch's exact value comparisons, including the two signs of zero."""
    if tile <= 0:
        raise ValueError('Invalid count tile')
    if original.shape != updated.shape:
        raise ValueError('Mismatched parameter shapes')
    if original.numel() <= tile:
        return int(np.count_nonzero((original.to(dtype) != updated.to(dtype)).numpy()))
    count = 0
    for old, new in zip(original.reshape(-1).split(tile), updated.reshape(-1).split(tile), strict=True):
        count += int(np.count_nonzero((old.to(dtype) != new.to(dtype)).numpy()))
    return count


@torch.no_grad()
def candidate_step(learner, gradients, token_counts, *, require_signal=True):
    """Same normalization, clipping, SGD, parameter order and whole-tensor norms as TrialLearner."""
    if len(token_counts) != 8 or any(type(n) is not int or n <= 0 for n in token_counts):
        raise ValueError('Expected eight complete token counts')
    if learner.master.keys() != gradients.keys():
        raise ValueError('Incomplete parameter set')
    total = sum(token_counts)
    for name, master in learner.master.items():
        master.grad = gradients[name].to(device='cpu', dtype=torch.float32, copy=True).div_(total)
    norm = torch.nn.utils.clip_grad_norm_(list(learner.master.values()), 1.0, error_if_nonfinite=True).item()
    if require_signal and norm <= 0:
        raise ValueError('No update signal')
    before = {name: master.detach().clone() for name, master in learner.master.items()}
    learner.optimizer.step()
    learner.optimizer.zero_grad(set_to_none=True)
    squared_delta = 0.
    changed = 0
    for name, p in learner.model.named_parameters():
        value = learner.master[name]
        original = before.pop(name)
        changed += changes(original, value, p.dtype)
        # The clone has no remaining users. Reuse it for the same FP32
        # subtraction, then reduce the complete parameter in the same order.
        torch.sub(value, original, out=original)
        squared_delta += original.norm().item() ** 2
    if not math.isfinite(squared_delta) or (require_signal and squared_delta <= 0):
        raise RuntimeError('Invalid FP32 update')
    learner.project()
    return dict(valid_tokens=total, norm=norm, delta_l2=math.sqrt(squared_delta), bf16_changes=changed)


def shapes(model, full):
    width = {'0.6B': 1024, '1.7B': 2048}[model]
    sizes = {'model.embed_tokens.weight': (151936 if full else 4096, width)}
    fields = {'self_attn.q_proj': (2048, width), 'self_attn.k_proj': (1024, width),
              'self_attn.v_proj': (1024, width), 'self_attn.o_proj': (width, 2048),
              'self_attn.q_norm': (128,), 'self_attn.k_norm': (128,),
              'mlp.gate_proj': (3 * width, width), 'mlp.up_proj': (3 * width, width),
              'mlp.down_proj': (width, 3 * width), 'input_layernorm': (width,),
              'post_attention_layernorm': (width,)}
    for i in range(28 if full else 1):
        for field, shape in fields.items():
            sizes[f'model.layers.{i}.{field}.weight'] = shape
    sizes['model.norm.weight'] = (width,)
    if full and (len(sizes) != 310 or sum(map(math.prod, sizes.values())) != PARAMETERS[model]):
        raise ValueError('Incorrect full parameter layout')
    return sizes


class SyntheticModel:
    def __init__(self, sizes, generator):
        self.destinations = {k: torch.randn(size, generator=generator, device='cpu').mul_(0.02).bfloat16()
                             for k, size in sizes.items()}

    def named_parameters(self):
        return self.destinations.items()


def measure(model, full, repeats):
    if repeats < 1:
        raise ValueError('Expected at least one timing pair')
    sizes = shapes(model, full)
    elements = sum(map(math.prod, sizes.values()))
    generator = torch.Generator(device='cpu').manual_seed(2026121102)
    counts = [1473, 1040, 2084, 1388, 1218, 2184, 1606, 1188]
    scale = 1.3 * sum(counts) / math.sqrt(elements)
    inputs = SyntheticModel(sizes, generator)
    gradients = {k: torch.randn(size, generator=generator, device='cpu').mul_(scale)
                 for k, size in sizes.items()}
    gradient_digest = tensor_digest(gradients)
    timings = {'baseline': [], 'candidate': []}
    signature = None
    methods = {'baseline': TrialLearner.step, 'candidate': candidate_step}
    for pair in range(repeats + 1):
        order = list(methods) if pair % 2 == 0 else list(reversed(methods))
        for label in order:
            # Both paths get independent copies and exactly the same input data.
            model_copy = deepcopy(inputs)
            learner = TrialLearner(model_copy)
            start = perf_counter()
            result = methods[label](learner, gradients, counts)
            elapsed = perf_counter() - start
            if pair:
                timings[label].append(elapsed)
            if pair == 0:
                state = dict(master=tensor_digest(learner.master), bf16=tensor_digest(dict(model_copy.named_parameters())),
                             optimizer=learner.optimizer.state_dict(), step=result)
                if signature is None:
                    signature = state
                elif signature != state:
                    raise RuntimeError('Master, projection, optimizer or statistics changed')
            if result != signature['step']:
                raise RuntimeError('SGD metrics changed')
            del learner, model_copy
    if tensor_digest(gradients) != gradient_digest:
        raise RuntimeError('Input gradients changed')
    baseline = statistics.median(timings['baseline'])
    candidate = statistics.median(timings['candidate'])
    return dict(model=model, synthetic=True, full_shapes=full, tensors=len(sizes), elements=elements,
                timings_s=timings, baseline_s=baseline, candidate_s=candidate, speedup=baseline/candidate,
                gradient_sha256=gradient_digest, verified=signature, tile=TILE, device='cpu',
                torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads(),
                machine=platform.machine(), command=sys.argv, probe=sha(Path(__file__)),
                recovery=sha(Path(recovery_gate.__file__)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=PARAMETERS, required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--repeats', type=int, default=4)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.output:
        with args.output.open('x', encoding='utf-8') as output:
            try:
                report = measure(args.model, args.full, args.repeats)
            except BaseException as exc:
                json.dump(dict(error=repr(exc), command=sys.argv), output)
                raise
            json.dump(report, output, allow_nan=False, indent=2)
    else:
        report = measure(args.model, args.full, args.repeats)
    print(json.dumps(report, allow_nan=False))
