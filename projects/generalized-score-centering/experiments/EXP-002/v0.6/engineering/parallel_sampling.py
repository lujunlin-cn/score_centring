"""Run paired, isolated author_smoke decodes on the explicitly selected spare cards.

On either host, run `python3 -Bu parallel_sampling.py trial01 --devices 2 --length 128`.
Each local process replays an independent width-two trajectory. Offset zero is
anchored to the published g02 tokens and full-probability hashes. All offsets
must match an independent call to the frozen sampler with the same seed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time

BASE = Path('/root/work/hajimi2026')
CODE = BASE / 'releases/gsc06-formal-2210709/code'
STORE = Path('/root/work/filestorage/ckpt/exp002-v06')
GATE = STORE / 'workspaces/exp002-v06-2x4-run001-g02'
NODE = int('worker' in socket.gethostname())
WIDTH = 2
LENGTHS = (32, 128, 512, 1024)
PARITY_SHA = 'c54dc741efe9461ec08fa8ec49d7de677ff63ccfdec6b7dd07b18af4e83af93b'
TRACE_SHA = ('0663af09d946e31cb00556f94a2a5ac87bbd252d9df067d1f388f0aa16dc5d82',
             'afe30f4045f9011703788e8f3567ac584a716ff80e32d0f95691ba9b0b1ada73')


def build_sections(model):
    """Keep prefix-dependent KV and eager attention outside all fixed-shape sections."""
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    body = model.model
    if model.training or model.config._attn_implementation != 'eager':
        raise ValueError('Expected an eval-mode Qwen3 eager model')
    if any(kind != 'full_attention' for kind in model.config.layer_types):
        raise ValueError('Expected only full causal attention layers')

    def project(layer, hidden, cos, sin):
        attn = layer.self_attn
        inputs = layer.input_layernorm(hidden)
        shape = (*inputs.shape[:-1], -1, attn.head_dim)
        q = attn.q_norm(attn.q_proj(inputs).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(inputs).view(shape)).transpose(1, 2)
        v = attn.v_proj(inputs).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        return hidden, q, k, v

    def first(token, position):
        hidden = body.embed_tokens(token)
        cos, sin = body.rotary_emb(hidden, position)
        return cos, sin, *project(body.layers[0], hidden, cos, sin)

    yield first
    for index, layer in enumerate(body.layers):
        def section(context, residual, cos, sin, layer=layer, index=index):
            context = context.reshape(*residual.shape[:-1], -1).contiguous()
            hidden = residual + layer.self_attn.o_proj(context)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
            if index + 1 == len(body.layers):
                return model.lm_head(body.norm(hidden))[:, -1, :].float()
            return project(body.layers[index + 1], hidden, cos, sin)
        yield section


class Captured:
    """Record one deterministic NPU section. Inputs and outputs live across replays."""
    def __init__(self, function, inputs):
        import torch
        self.inputs = tuple(x.clone() for x in inputs)
        for _ in range(3):
            function(*self.inputs)
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, stream=torch.npu.current_stream()):
            self.outputs = function(*self.inputs)

    def __call__(self, *inputs):
        for target, source in zip(self.inputs, inputs, strict=True):
            if target.shape != source.shape or target.dtype != source.dtype:
                raise ValueError('Static decode input changed')
            target.copy_(source)
        self.graph.replay()
        return self.outputs


class Decoder:
    """One unpadded token. Only earlier K/V and the current token can be attended."""
    def __init__(self, model, capture=Captured):
        self.model = model
        self.sections = list(build_sections(model))
        self.capture = capture
        self.ready = False

    def __call__(self, token, position, history):
        import torch
        from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward
        if token.shape != (WIDTH, 1) or len(history) + 1 != len(self.sections):
            raise ValueError('Expected width-two single-step state')
        if not self.ready:
            self.sections[0] = self.capture(self.sections[0], (token, position))
        cos, sin, *outputs = self.sections[0](token, position)
        updated = []
        length = history[0][0].shape[-2] + 1
        mask = cos.new_zeros((WIDTH, 1, 1, length))
        for index, layer in enumerate(self.model.model.layers):
            residual, query, key, value = outputs
            old_key, old_value = history[index]
            key = torch.cat((old_key, key), dim=-2)
            value = torch.cat((old_value, value), dim=-2)
            updated.append((key, value))
            attention = layer.self_attn
            context, _ = eager_attention_forward(attention, query, key, value, mask,
                                                  scaling=attention.scaling, dropout=0.0)
            args = context, residual, cos, sin
            if not self.ready:
                self.sections[index + 1] = self.capture(self.sections[index + 1], args)
            outputs = self.sections[index + 1](*args)
        self.ready = True
        return outputs, updated


def replay(model, prompt, seed, length, decoder=None):
    """Use the frozen prefill, probabilities and draw function outside capture."""
    from policy import probabilities, sample, torch
    rng = torch.Generator(device=prompt.device).manual_seed(seed)
    token, q, past = sample(model, prompt, None, rng)
    tokens, rows = [token], [q]
    if decoder is not None:
        history = [(item[0], item[1]) for item in past]
        positions = torch.arange(prompt.shape[1], prompt.shape[1] + length - 1, device=prompt.device)
    for step in range(length - 1):
        if decoder is None:
            token, q, past = sample(model, token, past, rng)
        else:
            logits, history = decoder(token, positions[step:step+1].view(1, 1), history)
            q = probabilities(logits)
            token = torch.multinomial(q, num_samples=1, generator=rng)
        tokens.append(token)
        rows.append(q)
    return torch.stack(tokens).squeeze(-1).cpu(), torch.stack(rows).cpu()


def hashes(ids, weights):
    import torch
    if weights.dtype != torch.float32 or weights.ndim != 3 or weights.shape[:2] != ids.shape:
        raise ValueError('Expected FP32 rows paired with token ids')
    return {n: hashlib.sha256(memoryview(weights[:n].contiguous().numpy()).cast('B')).hexdigest()
            for n in (3, 8, *LENGTHS) if n <= len(ids)}


def check_reference(ids, digests, expected_ids, expected_hashes):
    reference = {k: v for k, v in expected_hashes.items() if k <= len(ids)}
    if len(ids) not in digests or ids.tolist() != expected_ids[:len(ids)] or digests != reference:
        raise ValueError('Token or full FP32 probability mismatch')


def smoke_inputs(name):
    """Only open the weight and smoke manifests and the single stress prompt."""
    from build_data import rows, sha
    from verify_inputs import MANIFESTS
    data = Path('data')
    if sha(CODE / 'policy.py') != '9b1e0bb7ed38e3f1c64030e29d0ea3cafe3338477edf40b9aa3598f97fc12ffd':
        raise ValueError('Frozen sampler changed')
    for file in (name + '.json', 'weights.json'):
        if sha(data/file) != MANIFESTS[file]:
            raise ValueError('Frozen inputs changed')
    prompt_file = data / (name + '_smoke.jsonl')
    meta = json.loads((data / (name + '.json')).read_text())
    if sha(prompt_file) != meta['splits']['smoke']['sha256']:
        raise ValueError('Smoke prompt changed')
    prompt, = rows(prompt_file)
    parity = GATE / 'parity/merged'
    summary, trace_path = parity / 'summary.json', parity / f'{name}_2.json'
    if sha(summary) != PARITY_SHA or sha(trace_path) != TRACE_SHA[NODE]:
        raise ValueError('Parity archive changed')
    trace = json.loads(trace_path.read_text())
    if prompt != trace['prompt']:
        raise ValueError('Prompt does not match parity trace')
    expected = {int(k):v for k,v in trace['short_q'].items()}
    for row in json.loads(summary.read_text()):
        if row['model'] == name and row['batch'] == WIDTH:
            expected[row['length']] = row['q_sha256']
    return prompt, trace['ids'], expected


def wait_for_peers(root, slot, devices, mode):
    (root / f'ready_{slot}_{mode}').touch(exist_ok=False)
    deadline = time.monotonic() + 300
    while not all((root / f'ready_{other}_{mode}').exists() for other in devices):
        if time.monotonic() > deadline:
            raise TimeoutError('Another device did not reach the paired run')
        time.sleep(0.05)


def bench(root, devices, rank, length):
    slot = devices[rank]
    os.chdir(GATE / f'node_{NODE}')
    sys.path.insert(0, str(CODE))
    from policy import MODELS, VOCAB, load, seed_for, torch
    from build_data import record
    name = MODELS[NODE]
    prompt_ids, expected_ids, expected_q = smoke_inputs(name)
    model = load(name, 0, learner=False)
    if torch.npu.device_count() != 1:
        raise RuntimeError('Expected a single visible card per process')
    seed = seed_for(2026121102, 'parity', name, WIDTH)
    prompt = torch.tensor([prompt_ids] * WIDTH, device='npu:0')
    decoder = Decoder(model)
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.no_grad(), torch.npu.stream(stream):
        start = time.monotonic()
        ids, q = replay(model, prompt, seed, 8, decoder)
        check_reference(ids, hashes(ids, q), expected_ids, expected_q)
        print('CAPTURE', slot, time.monotonic()-start, flush=True)
        if rank:
            seed = seed_for(2026121102, 'parallel_smoke', name, rank * WIDTH)
        for mode, path in [('hf', None), ('graph', decoder)]:
            wait_for_peers(root, slot, devices, mode)
            torch.npu.reset_peak_memory_stats(0)
            begin = time.monotonic()
            ids, q = replay(model, prompt, seed, length, path)
            torch.npu.synchronize()
            end = time.monotonic()
            if q.shape != (length, WIDTH, VOCAB):
                raise ValueError('Unexpected vocabulary or width')
            observed = hashes(ids, q)
            result = dict(mode=mode, model=name, slot=slot, offset=rank*WIDTH, seed=seed, length=length,
                          batch=WIDTH, begin=begin, end=end, elapsed_s=end-begin,
                          tokens_per_second=length*WIDTH/(end-begin), peak_bytes=torch.npu.max_memory_allocated(0),
                          q_sha256=observed, tokens=ids.tolist())
            record(root / f'device_{slot}_{mode}.json', result)
            if rank == 0 or mode == 'graph':
                check_reference(ids, observed, expected_ids, expected_q)
            if mode == 'hf':
                expected_ids, expected_q = ids.tolist(), observed
            print('MATCH' if mode == 'graph' else 'BASE', slot, length, mode, end-begin, observed[length], flush=True)
            del ids, q


def allowed():
    state = json.loads((GATE / f'node_{NODE}/run_manifest.json').read_text())
    return (state['host'] == socket.gethostname() and state['stage'] == 'gradient' and state['status'] == 'RUNNING'
            and not any((GATE / 'node_0/gradient/pair_0_1').glob('*_B_long.json')))


def watch_supervisor(pid):
    while True:
        if os.getppid() != pid:
            os._exit(3)
        time.sleep(0.5)


def run(args):
    root = STORE / f'engineering-sampling-{args.tag}' / f'node_{NODE}'
    if not allowed():
        raise RuntimeError('Spare window closed')
    if args.rank is not None:
        pid = int(os.environ['SAMPLING_PROBE_SUPERVISOR'])
        if os.getppid() != pid or os.environ['ASCEND_RT_VISIBLE_DEVICES'] != str(args.devices[args.rank]):
            raise RuntimeError('Missing supervisor or device mismatch')
        threading.Thread(target=watch_supervisor, args=(pid,), daemon=True).start()
        bench(root, args.devices, args.rank, args.length)
        return
    root.mkdir(parents=True)
    processes = []
    try:
        for rank, device in enumerate(args.devices):
            env = dict(os.environ, SAMPLING_PROBE_SUPERVISOR=str(os.getpid()),
                       ASCEND_RT_VISIBLE_DEVICES=str(device), HF_HUB_OFFLINE='1',
                       TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
            env.pop('EXP002_PAIR', None)
            command = [sys.executable, '-Bu', str(Path(__file__).resolve()), *sys.argv[1:], '--rank', str(rank)]
            processes.append(subprocess.Popen(command, env=env))
        while True:
            if not allowed():
                print('RELEASE_SPARE', flush=True)
                raise SystemExit(3)
            status = [p.poll() for p in processes]
            if any(code not in (None, 0) for code in status):
                raise RuntimeError(f'Sampling error {status}')
            if all(code == 0 for code in status):
                break
            time.sleep(0.5)
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        for p in processes:
            p.wait()
    report = dict(host=socket.gethostname(), source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  devices=args.devices, length=args.length, width=WIDTH)
    for mode in ('hf', 'graph'):
        runs = [json.loads((root/f'device_{slot}_{mode}.json').read_text()) for slot in args.devices]
        span = max(item['end'] for item in runs) - min(item['begin'] for item in runs)
        report[mode] = dict(span_s=span, tokens_per_second=WIDTH*args.length*len(runs)/span)
    report['throughput_ratio'] = report['hf']['span_s'] / report['graph']['span_s']
    with (root/'summary.json').open('x') as fd:
        json.dump(report, fd, indent=2)
    print('PAIRED', json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--devices', nargs='+', type=int, choices=range(4), required=True)
    parser.add_argument('--length', type=int, choices=LENGTHS, default=128)
    parser.add_argument('--rank', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,48}', args.tag) or len(set(args.devices)) != len(args.devices):
        parser.error('Expected unique local devices and a fresh simple label')
    run(args)
