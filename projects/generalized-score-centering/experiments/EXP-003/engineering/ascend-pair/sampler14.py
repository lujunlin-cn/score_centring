"""Run one isolated eight-response Qwen3-14B draw and independent eager KV force."""
from pathlib import Path
import sys
import time

from probe import ROOT, initialize


PATH = Path('/root/work/filestorage/models/Qwen3-14B')


def check_files():
    from runtime11 import read
    from hashlib import sha1, sha256
    report = read(ROOT/'inventory01/model.json')
    pins = read(Path(__file__).with_name('qwen3_14b_pins.json'))
    if (not report['verified'] or report['revision'] != pins['revision'] or
            report['elements'] != 14_768_307_200 or report['tensors'] != 443 or
            set(report['files']) != set(pins['files'])):
        raise ValueError('Missing verified inventory')
    for name, entry in report['files'].items():
        expected = pins['files'][name]
        if not entry['ok'] or (PATH/name).stat().st_size != expected['size']:
            raise ValueError(f'Changed size or unverified inventory for {name}')
        checksum = sha256()
        blob = sha1(f'blob {expected["size"]}\0'.encode())
        with (PATH/name).open('rb') as f:
            for block in iter(lambda: f.read(8 * 1024**2), b''):
                checksum.update(block)
                if not expected.get('sha256'):
                    blob.update(block)
        if (checksum.hexdigest() != entry['sha256'] or
                (checksum.hexdigest() != expected['sha256'] if expected.get('sha256')
                 else blob.hexdigest() != expected['git_blob'])):
            raise ValueError(f'Changed {name}')
    return report


def model():
    import torch
    from transformers import Qwen3ForCausalLM
    net = Qwen3ForCausalLM.from_pretrained(PATH, local_files_only=True, dtype=torch.bfloat16,
                                           attn_implementation='eager').eval()
    if (sum(x.numel() for x in net.parameters()) != 14_768_307_200 or
            len(list(net.parameters())) != 443 or net.config.hidden_size != 5120 or
            net.config.num_attention_heads != 40 or net.config.num_key_value_heads != 8 or
            net.config.head_dim != 128 or net.config.tie_word_embeddings):
        raise ValueError('Unexpected architecture')
    return net


def inputs():
    from policy import DATA
    from transformers import AutoTokenizer
    from probe_paired_step import smoke_inputs
    from interfaces import messages
    row, _, pins = smoke_inputs(DATA)
    tok = AutoTokenizer.from_pretrained(PATH, local_files_only=True)
    prefix = tok.apply_chat_template(messages('D', row), tokenize=True, add_generation_prompt=True,
                                     enable_thinking=False, return_dict=False)
    if tok.eos_token_id != 151645 or not 1 <= len(prefix) <= 512:
        raise ValueError('Prompt or EOS changed')
    return row, prefix, tok, set(tok.get_vocab().values())


def draw14(sampler, i=0):
    import torch
    import verl.utils.activation_offload
    from runtime11 import SEEDS, draw, digest
    from train11 import _verify_trace
    row, prefix, tok, valid = inputs()
    case = dict(row, semantic_id=digest([row['semantic_id'], 'smoke', i]))
    torch.npu.set_device(0)
    trace, parts = draw(sampler, tok, valid, case, prefix, SEEDS[0], 'train')
    _verify_trace(trace, case, prefix, SEEDS[0], tok, valid)
    return trace, parts


def main(folder):
    from concurrent.futures import ThreadPoolExecutor
    import torch
    from runtime11 import publish, digest, release_sampler
    from equivalence11 import _forced
    check_files()
    print('CHECKED', flush=True)
    torch.npu.set_device(0)
    sampler = model().requires_grad_(False).to('npu:0')
    torch.npu.set_device(1)
    initial = model().requires_grad_(False).to('npu:1')
    print('LOADED', flush=True)
    timings = []
    start = time.perf_counter()
    trace, parts = draw14(sampler)
    timings.append(time.perf_counter()-start)
    publish(folder/'trace.json', trace)
    print('FIRST', timings[0], trace['valid_tokens'], [x[2] for x in parts], flush=True)
    def verify():
        torch.npu.set_device(1)
        prefix = torch.tensor([trace['prompt']]*2, device='npu:1')
        t0 = time.perf_counter()
        proof = _forced(initial, prefix, trace, parts)
        proof['seconds'] = time.perf_counter()-t0
        publish(folder/'forced.json', proof)
        print('FORCED', proof, flush=True)
        return proof
    with ThreadPoolExecutor(1) as executor:
        result = executor.submit(verify)
        for i in range(2):
            t0 = time.perf_counter()
            clone, batches = draw14(sampler)
            timings.append(time.perf_counter()-t0)
            del batches
            if clone != trace:
                raise RuntimeError('14B replay drift')
            print('REPEAT', i, timings[-1], flush=True)
        proof = result.result()
    publish(folder/'result.json', dict(trace=digest(trace), valid_tokens=trace['valid_tokens'],
            timings=timings, force=proof, q_sha256=trace['q_sha256'],
            peak=[torch.npu.max_memory_allocated(i) for i in (0,1)]))
    release_sampler(sampler)


if __name__ == '__main__':
    folder = ROOT/sys.argv[1]
    initialize(folder)
    main(folder)
