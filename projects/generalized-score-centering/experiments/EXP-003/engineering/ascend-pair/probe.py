"""Two-NPU engineering probe against the immutable Qwen3 release, using author_smoke."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

RELEASE = Path('/root/work/hajimi2026/releases/gsc11-six-6486504be6')
RELEASE_SHA = '76c83fe4c2c66cd63b2e502e386a20fb8db2878e26f2975152e3e61788527c4e'
ROOT = Path('/root/work/hajimi2026/gsc-opt2-20261215')
DATASET = Path('/root/work/filestorage/datasets/exp002-countdown-v0.6')
NAME = 'Qwen3-1.7B'
PARAMS = 1720574976


def pair_slot():
    slot = int(os.environ.get('GSC_ACCEPT17_SLOT', '0'))
    if slot not in range(3):
        raise ValueError('Invalid engineering pair')
    return slot


def initialize(folder):
    folder.mkdir(exist_ok=False, parents=True)
    pages = None
    if os.environ.get('GSC_OPT_SMALL_PAGES') == '1':
        from host_pages import process_pages
        pages = process_pages(True)
    raw = (RELEASE / 'release.json').read_bytes()
    if sha256(raw).hexdigest() != RELEASE_SHA:
        raise ValueError('Release mismatch')
    for name, expected in json.loads(raw)['files'].items():
        if name.startswith('code/') and sha256((RELEASE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Changed reference {name}')
    sys.path.insert(0, str(RELEASE / 'code'))
    os.chdir(DATASET)
    os.environ.update(OMP_NUM_THREADS='6', OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', GSC_LAYOUT='six')
    from runtime11 import SEEDS, pair_for, publish
    pair = pair_for(pair_slot())
    if 'GSC_ACCEPT17_SLOT' in os.environ and os.environ.get('ASCEND_RT_VISIBLE_DEVICES') != pair:
        raise ValueError('Wrong NPU mapping for seed slot')
    os.environ['EXP002_PAIR'] = pair
    import torch
    import torch_npu
    if not torch.npu.is_available() or torch.npu.device_count() != 2:
        raise ValueError('Need two visible NPUs')
    torch.use_deterministic_algorithms(True)
    info = dict(host=platform.node(), torch=torch.__version__, npu=torch_npu.__version__,
                visible=pair, seed=SEEDS[pair_slot()],
                devices=[torch.npu.get_device_name(i) for i in range(2)], release=RELEASE_SHA,
                deterministic=torch.are_deterministic_algorithms_enabled(),
                process_thp_disabled=pages,
                script=sha256(Path(__file__).read_bytes()).hexdigest())
    publish(folder/'environment.json', info)
    print('ENV', info, flush=True)


def smoke():
    from policy import DATA, load
    from probe_paired_step import scoped, smoke_inputs
    from runtime11 import read
    from transformers import AutoTokenizer
    import verl.utils.activation_offload
    base, prompt, pins = scoped(smoke_inputs, MODEL=NAME)(DATA)
    tokenizer = AutoTokenizer.from_pretrained(read(DATA/'weights.json')[NAME]['path'], local_files_only=True)
    return base, prompt, pins, load(NAME, 0, learner=False), tokenizer, set(tokenizer.get_vocab().values())


def sample_group(inputs, index=0):
    import torch
    from runtime11 import SEEDS, digest, draw
    from train11 import _verify_trace
    torch.npu.set_device(0)
    base, prompt, _, sampler, tokenizer, valid = inputs
    row = dict(base, semantic_id=digest([base['semantic_id'], 'smoke', index]))
    seed = SEEDS[pair_slot()]
    trace, parts = draw(sampler, tokenizer, valid, row, prompt, seed, 'train')
    _verify_trace(trace, row, prompt, seed, tokenizer, valid)
    return trace, parts


def workload(learner, prefix, ids, q, factors, arm, reference=False):
    from objective import backward_fp32, prefix_reference
    import accelerated_learner
    if reference:
        terms = prefix_reference(learner, prefix, ids, q, factors, arm, monolithic=False)
    elif arm == 'A':
        terms = accelerated_learner.replay(learner, prefix, ids, None, factors, arm)
    else:
        scores = accelerated_learner.replay(learner, prefix, ids, q, None, arm, trace=True)
        terms = [-(score * factor).sum() for (score, _), factor in zip(scores, factors, strict=True)]
    gradients = {}
    backward_fp32(learner, terms, gradients)
    return gradients


def timing(learner, trace, part, length, arm):
    import torch
    from gradient_gate import inspect
    from recovery_gate import tensor_digest
    device = next(learner.parameters()).device
    torch.npu.set_device(device.index)
    ids, q, lengths = part
    prefix = torch.tensor([trace['prompt']] * 2, device=device)
    ids = ids[:length].to(device)
    q = q[:length].to(device)
    factors = torch.tensor([[1., -1.]] * length, device=device)
    factors *= torch.arange(length, device=device)[:, None] < torch.tensor(lengths, device=device)
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    start = perf_counter()
    gradients = workload(learner, prefix, ids, q, factors, arm)
    torch.npu.synchronize()
    elapsed = perf_counter() - start
    peak = torch.npu.max_memory_allocated()
    ref = workload(learner, prefix, ids, q, factors, arm, True) if length <= 8 else None
    info = inspect(learner, gradients, ref)
    if info['elements'] != PARAMS or info['tensors'] != 310 or not info.get('rel_l2', 0) <= 0.015625:
        raise RuntimeError(str({k: v for k, v in info.items() if k != 'data'}))
    info.pop('data')
    info.update(arm=arm, positions=length, seconds=elapsed, peak_bytes=peak, sha256=tensor_digest(gradients))
    print('MEASURE', info, flush=True)
    return info


def profile_slice(learner, trace, part, folder):
    import torch
    import torch_npu.profiler as p
    from accelerated_learner import replay
    device = next(learner.parameters()).device
    torch.npu.set_device(device.index)
    ids, q, _ = part
    prefix = torch.tensor([trace['prompt']] * 2, device=device)
    ids = ids[:128].to(device)
    q = q[:128].to(device)
    factors = torch.ones(ids.shape[:2], device=device)
    terms = replay(learner, prefix, ids, q, factors, 'A')
    loss = torch.stack(terms[-16:]).sum()
    learner.zero_grad(set_to_none=True)
    torch.npu.synchronize()
    config = p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1,
                                   aic_metrics=p.AiCMetrics.AiCoreNone, data_simplification=False)
    with p.profile(activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                   record_shapes=True, profile_memory=False, with_stack=False,
                   on_trace_ready=p.tensorboard_trace_handler(str(folder/'profile')),
                   experimental_config=config) as profiler:
        loss.backward()
        torch.npu.synchronize()
        profiler.step()
    print('PROFILE', len(ids), [str(x) for x in (folder/'profile').rglob('*.csv')], flush=True)


def baseline(folder):
    from policy import load
    from runtime11 import publish, release_sampler
    inputs = smoke()
    print('SAMPLER_READY', inputs[2], flush=True)
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(sample_group, inputs)
        learner = load(NAME, 1, learner=True)
        trace, parts = job.result()
    publish(folder/'trace.json', trace)
    print('DRAW_LOAD', perf_counter()-start, trace['rewards'], [p[2] for p in parts], flush=True)
    part = max(parts, key=lambda p: len(p[0]))
    for i, length in enumerate((3, 8, len(part[0]), len(part[0]))):
        for arm in ('A', 'B') if i % 2 == 0 else ('B', 'A'):
            publish(folder/f'probe_{i}_{arm}.json', timing(learner, trace, part, length, arm))
    release_sampler(inputs[3])
    profile_slice(learner, trace, part, folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    args = parser.parse_args()
    out = ROOT / args.run
    initialize(out)
    baseline(out)
