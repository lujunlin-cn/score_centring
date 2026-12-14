"""Four independent width-two Countdown samples in one eight-lane decode.

Standalone Ascend smoke comparison, run from an isolated deployment directory:
    python3 -Bu fused_behavior.py NEW_OUTPUT_DIR --device 2 --length 128 1024
The reference is the released width-two graph sampler, with one independent
Generator per offset. Optional --eager verifies both paths against HF eager.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

G03 = Path('/root/work/hajimi2026/releases/gsc06-g03-61f7c82')
GATE = Path('/root/work/filestorage/ckpt/exp002-v06/workspaces/exp002-v06-2x4-run001-g02')
CANDIDATE = '6bd9d2acfa8612e2847c326ab11405473e885ea26e36716073209ecfd6ec714f'
WIDTH = 2
PAIRS = 4
BATCH = WIDTH * PAIRS


def build_sections(model):
    """Keep hidden-state RMSNorm at two rows and all GEMMs at eight rows."""
    import torch
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    body = model.model
    if (model.training or model.config._attn_implementation != 'eager'
            or any(kind != 'full_attention' for kind in model.config.layer_types)):
        raise ValueError('Expected Qwen3 full-attention eager model in eval mode')

    def normalize(module, x):
        return torch.cat([module(rows.contiguous()) for rows in x.split(WIDTH, dim=0)], dim=0)

    def project(layer, hidden, cos, sin):
        attention = layer.self_attn
        inputs = normalize(layer.input_layernorm, hidden)
        shape = (*inputs.shape[:-1], -1, attention.head_dim)
        query = attention.q_norm(attention.q_proj(inputs).view(shape)).transpose(1, 2)
        key = attention.k_norm(attention.k_proj(inputs).view(shape)).transpose(1, 2)
        value = attention.v_proj(inputs).view(shape).transpose(1, 2)
        query, key = apply_rotary_pos_emb(query, key, cos, sin)
        return hidden, query, key, value

    def first(token, position):
        hidden = body.embed_tokens(token)
        cos, sin = body.rotary_emb(hidden, position)
        return cos, sin, *project(body.layers[0], hidden, cos, sin)

    yield first
    for index, layer in enumerate(body.layers):
        def section(context, residual, cos, sin, layer=layer, index=index):
            context = context.reshape(*residual.shape[:-1], -1).contiguous()
            hidden = residual + layer.self_attn.o_proj(context)
            hidden = hidden + layer.mlp(normalize(layer.post_attention_layernorm, hidden))
            if index + 1 == len(body.layers):
                return model.lm_head(normalize(body.norm, hidden))[:, -1, :].float()
            return project(body.layers[index+1], hidden, cos, sin)
        yield section


class FusedDecoder:
    """Static eight-lane projections with eager, unpadded attention over full KV."""
    def __init__(self, model, capture=None):
        from parallel_sampling import Captured
        self.model = model
        self.sections = list(build_sections(model))
        self.capture = Captured if capture is None else capture
        self.ready = False

    def __call__(self, token, position, history):
        import torch
        from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward
        if token.shape != (BATCH, 1) or len(history) + 1 != len(self.sections):
            raise ValueError('Expected 4 x 2 decode with complete history')
        if not self.ready:
            self.sections[0] = self.capture(self.sections[0], (token, position))
        cos, sin, *outputs = self.sections[0](token, position)
        mask = cos.new_zeros((BATCH, 1, 1, history[0][0].shape[-2] + 1))
        updated = []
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
                self.sections[index+1] = self.capture(self.sections[index+1], args)
            outputs = self.sections[index+1](*args)
        self.ready = True
        return outputs, updated


def sample_four(model, prompt, seeds, length, decoder, *, eos=None, on_pair=None):
    """Preserve four independent RNG streams while decoding all eight rows.

    Finished pairs continue through the merged decoder with their last token so
    the fused tensors retain a static batch. Their generated rows and q values
    are frozen at the same 16-token stop boundary used by the reference.
    """
    from policy import probabilities, sample, torch
    if (prompt.ndim != 2 or prompt.shape[0] != WIDTH or not 1 <= length <= 1024
            or len(seeds) != PAIRS or decoder.model is not model or model.training):
        raise ValueError('Expected four independent draws of the same width-two prompt')
    generators = [torch.Generator(device=prompt.device).manual_seed(seed) for seed in seeds]
    tokens = [[] for _ in seeds]
    weights = [[] for _ in seeds]
    histories = []
    with torch.no_grad():
        for rng, token_rows, q_rows in zip(generators, tokens, weights, strict=True):
            draw, q, past = sample(model, prompt, None, rng)
            token_rows.append(draw)
            q_rows.append(q)
            histories.append([(item[0], item[1]) for item in past])
        history = []
        for entries in zip(*histories, strict=True):
            keys, values = zip(*entries, strict=True)
            history.append((torch.cat(keys), torch.cat(values)))
        del histories, past
        token = torch.cat([rows[0] for rows in tokens], dim=0)
        positions = torch.arange(prompt.shape[1], prompt.shape[1] + length - 1, device=prompt.device)
        done = token[:, 0].eq(eos) if eos is not None else torch.zeros(BATCH, dtype=torch.bool, device=token.device)
        active = [True] * PAIRS
        results = [None] * PAIRS
        for step in range(1, length):
            logits, history = decoder(token, positions[step-1:step].view(1, 1), history)
            next_rows = []
            for pair, pair_logits in enumerate(logits.split(WIDTH, dim=0)):
                if active[pair]:
                    q = probabilities(pair_logits.contiguous())
                    draw = torch.multinomial(q, num_samples=1, generator=generators[pair])
                    tokens[pair].append(draw)
                    weights[pair].append(q)
                    next_rows.append(draw)
                else:
                    next_rows.append(token[pair*WIDTH:(pair+1)*WIDTH])
            token = torch.cat(next_rows, dim=0)
            if eos is not None:
                done |= token[:, 0].eq(eos)
            if eos is not None and (step + 1) % 16 == 0:
                completed = done.reshape(PAIRS, WIDTH).all(-1).cpu().tolist()
                for pair, finished in enumerate(completed):
                    if active[pair] and finished:
                        active[pair] = False
                        result = torch.stack(tokens[pair]).cpu()
                        results[pair] = result, torch.stack(weights[pair]).cpu()
                        tokens[pair].clear()
                        weights[pair].clear()
                        if on_pair is not None:
                            on_pair(pair, results[pair])
                if not any(active):
                    break
        for pair in range(PAIRS):
            if results[pair] is None:
                results[pair] = torch.stack(tokens[pair][:length]).cpu(), torch.stack(weights[pair][:length]).cpu()
                if on_pair is not None:
                    on_pair(pair, results[pair])
    return results


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def tensor_hash(tensor):
    array = tensor.contiguous().numpy()
    return hashlib.sha256(memoryview(array).cast('B')).hexdigest()


def describe(pair):
    from policy import ATOL, torch
    ids, weights = pair
    if (weights.dtype != torch.float32 or weights.shape[:2] != ids.shape[:2]
            or ids.shape[1:] != (WIDTH, 1) or weights.ndim != 3):
        raise ValueError('Malformed width-two sample')
    error = (weights.sum(-1, dtype=torch.float64) - 1).abs().max().item()
    if not 0 <= error <= ATOL or weights.min().item() < 0 or (weights.gather(-1, ids) <= 0).any():
        raise ValueError('Invalid FP32 multinomial probabilities')
    return dict(token_sha256=tensor_hash(ids), q_sha256=tensor_hash(weights),
                lane_q_sha256=[tensor_hash(weights[:, lane]) for lane in range(WIDTH)],
                tokens=ids[:, :, 0].tolist(), shape=list(weights.shape), row_error=error)


def compare(reference, candidate):
    from policy import torch
    result = []
    for i, ((ref_ids, ref_q), (ids, q)) in enumerate(zip(reference, candidate, strict=True)):
        if ids.shape != ref_ids.shape or q.shape != ref_q.shape:
            raise ValueError('Pair length or vocabulary changed')
        first_token = (ref_ids != ids).nonzero()
        first_q, maximum = None, 0.
        for t in range(0, len(q), 16):
            left, right = ref_q[t:t+16], q[t:t+16]
            if not torch.equal(left.view(torch.int32), right.view(torch.int32)):
                if first_q is None:
                    rows = (left.view(torch.int32) != right.view(torch.int32)).any(-1).nonzero()
                    first_q = [t + int(rows[0, 0]), int(rows[0, 1])]
                maximum = max(maximum, (left-right).abs().max().item())
        result.append(dict(offset=i*WIDTH, first_token=first_token[0, :2].tolist() if len(first_token) else None,
                           first_q=first_q, max_coordinate_error=maximum,
                           exact=not len(first_token) and first_q is None))
    if len(result) != PAIRS:
        raise ValueError('Missing pair comparison')
    return result


def bench(output, node, device, lengths, eager):
    from build_data import record, rows
    from parallel_sampling import Decoder, replay
    from policy import DATA, MODELS, VOCAB, load, seed_for, torch
    from verify_inputs import MANIFESTS

    name = MODELS[node]
    for file in ('data_manifest.json', 'weights.json', f'{name}.json'):
        if checksum(DATA / file) != MANIFESTS[file]:
            raise ValueError(f'Changed input {file}')
    smoke = json.loads((DATA / 'data_manifest.json').read_bytes())['splits']['smoke']
    tokenized = json.loads((DATA / f'{name}.json').read_bytes())['splits']['smoke']
    source, prompts = DATA / 'smoke.jsonl', DATA / f'{name}_smoke.jsonl'
    if (smoke['source'] != 'author_smoke' or checksum(source) != smoke['sha256']
            or checksum(prompts) != tokenized['sha256']):
        raise ValueError('Smoke inputs changed')
    row, = rows(source)
    prompt, = rows(prompts)
    seeds = [seed_for(2026121102, 'reward', row['semantic_id'], offset) for offset in range(0, BATCH, WIDTH)]
    record(output / 'input.json', dict(host=socket.gethostname(), model=name, device=device, command=sys.argv,
            g03=CANDIDATE, script=checksum(Path(__file__)), prompt=prompt, semantic_id=row['semantic_id'],
            lengths=lengths, seeds=seeds, offset_width=WIDTH, pairs=PAIRS, fixed_length=True))
    model = load(name, 0, learner=False)
    if torch.npu.device_count() != 1 or next(model.parameters()).dtype != torch.bfloat16:
        raise ValueError('Expected one NPU and BF16 model')
    prefix = torch.tensor([prompt]*WIDTH, device='npu:0')
    decoder = FusedDecoder(model)
    reference = Decoder(model)

    def timed(mode, length, sampler):
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats(0)
        start = time.monotonic()
        pairs = sampler()
        torch.npu.synchronize()
        seconds = time.monotonic() - start
        if any(q.shape != (length, WIDTH, VOCAB) for _, q in pairs):
            raise ValueError('Unexpected q shape')
        # Exclude verification work from both timers and keep hashing on the host.
        with ThreadPoolExecutor(max_workers=2) as pool:
            descriptions = list(pool.map(describe, pairs))
        timing = dict(mode=mode, length=length, seconds=seconds, tokens_per_second=BATCH*length/seconds,
                      peak_bytes=torch.npu.max_memory_allocated(0), pairs=descriptions)
        record(output / f'{mode}_{length}.json', timing)
        print('MEASURED', name, mode, length, seconds, timing['tokens_per_second'], timing['peak_bytes'], flush=True)
        return pairs, timing

    def independent(length, path):
        results = []
        for seed in seeds:
            ids, q = replay(model, prefix, seed, length, path)
            results.append((ids.unsqueeze(-1), q))
        return results

    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.no_grad(), torch.npu.stream(stream):
        for length in (8, *lengths):
            baseline, timing = timed('graph2', length, lambda: independent(length, reference))
            if eager or length == 8:
                hf, _ = timed('hf2', length, lambda: independent(length, None))
                differences = compare(hf, baseline)
                record(output / f'hf_comparison_{length}.json', differences)
                if not all(d['exact'] for d in differences):
                    raise RuntimeError('Existing width-two graph disagrees with eager')
                del hf
            fused, measured = timed('fused8', length, lambda: sample_four(model, prefix, seeds, length, decoder))
            differences = compare(baseline, fused)
            hashes_equal = timing['pairs'] == measured['pairs']
            success = hashes_equal and all(d['exact'] for d in differences)
            result = dict(exact=success, length=length, includes_capture=length == 8, pairs=differences,
                          speedup=timing['seconds']/measured['seconds'])
            record(output / f'comparison_{length}.json', result)
            print('COMPARISON', name, json.dumps(result), flush=True)
            if not success:
                raise RuntimeError('Fused decoder changed a token or FP32 distribution')
            del baseline, fused
    record(output / 'paired.json', dict(engineering_only=True, lengths=lengths, model=name,
                                        files={p.name: checksum(p) for p in sorted(output.iterdir())}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--length', type=int, choices=(128, 1024), nargs='+', default=[128, 1024])
    parser.add_argument('--device', type=int, choices=(0, 1, 2, 3), required=True)
    parser.add_argument('--eager', action='store_true')
    args = parser.parse_args()
    if os.environ.get('EXP002_PAIR') or args.length != sorted(set(args.length)):
        parser.error('Expected isolated probe, distinct lengths in ascending order')
    output = args.output.resolve()
    manifest = G03 / 'candidate.json'
    if checksum(manifest) != CANDIDATE:
        raise ValueError('Unexpected g03 release')
    for file, pin in json.loads(manifest.read_bytes())['files'].items():
        if checksum(G03 / file) != pin:
            raise ValueError(f'Changed release file {file}')
    node = int('worker' in socket.gethostname())
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=str(args.device), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    os.chdir(GATE / f'node_{node}')
    sys.path.insert(0, str(G03 / 'code'))
    output.mkdir()
    bench(output, node, args.device, args.length, args.eager)


if __name__ == '__main__':
    main()
