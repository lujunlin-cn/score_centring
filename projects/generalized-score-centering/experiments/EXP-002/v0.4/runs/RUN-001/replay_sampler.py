"""Replay recorded NPU draws only. No new validation groups or parameter updates."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

CODE = Path('/root/work/hajimi2026/releases/gsc04-0e60d21/code')
sys.path.insert(0, str(CODE))
from build_data import CORPUS, MODELS, STORAGE, sha

WORK = STORAGE/'ckpt/exp002-v04/workspaces'
GATE = WORK/'exp002-v04-2x4-run001-g02'


def read(path):
    return json.loads(path.read_bytes())


def replay(device):
    from policy import load, sample, seed_for, torch
    from transformers import AutoTokenizer
    from verify_inputs import verify_inputs
    os.chdir(CORPUS)
    verify_inputs(CORPUS/'data')
    node = device // 2
    model = MODELS[node]
    original = GATE/f'node_{node}/reward'
    supplement = WORK/f'run001-g02-complete/node_{node}'
    retry = WORK/f'run001-g02-format/node_{node}'
    if not (retry/'summary.json').is_file():
        raise ValueError('Wait for completed retry')
    tokenizer = AutoTokenizer.from_pretrained(STORAGE/'models'/model, local_files_only=True)
    sampler = load(model, 0, learner=False)
    equal_ids = [i for token,i in tokenizer.get_vocab().items() if '=' in token]
    if not equal_ids or tokenizer.eos_token_id != 151645:
        raise ValueError('Unexpected vocabulary')
    with torch.no_grad():
        for phase in ('first','format'):
            for index in range(device % 2, 32, 2):
                pair = 'pair_0_1' if index < 16 else 'pair_2_3'
                path = Path(pair)/f'group_{index:02d}.json'
                source = retry if phase == 'format' else original
                if phase == 'first' and not (source/path).is_file():
                    source = supplement
                group = read(source/path)
                if group['model'] != model or group['index'] != index or group['batch'] != 1:
                    raise ValueError('Wrong trace')
                expected = group['outcomes'][0]
                length = min(48, len(expected['tokens']))
                tokens = []
                rows = []
                past = None
                prompt = torch.tensor([group['prompt']], device='npu:0')
                inputs = prompt
                rng = torch.Generator(device=prompt.device).manual_seed(group['seeds'][0])
                for _ in range(length):
                    inputs, q, past = sample(sampler, inputs, past, rng)
                    tokens.append(inputs)
                    rows.append(q)
                ids = torch.stack(tokens).flatten().cpu().tolist()
                weights = torch.cat(rows).cpu()
                if ids != expected['tokens'][:length]:
                    raise ValueError(f'Lane 0 draw mismatch {phase} {model} {index}')
                checksum = hashlib.sha256(memoryview(weights.numpy()).cast('B')).hexdigest()
                complete = length == len(expected['tokens'])
                if complete and checksum != expected['q_sha256']:
                    raise ValueError('Complete probability hash mismatch')
                first = [ids[0]]
                for lane, seed in enumerate(group['seeds']):
                    if seed != seed_for(2026121102, 'reward', group['semantic_id'], lane):
                        raise ValueError('Wrong seed')
                    if lane:
                        rng.manual_seed(seed)
                        first.append(torch.multinomial(rows[0], 1, generator=rng).item())
                if first != [o['tokens'][0] for o in group['outcomes']]:
                    raise ValueError(f'First draw mismatch {phase} {model} {index}')
                stop = next((t for t,v in enumerate(ids) if v in equal_ids or v == 151645), None)
                event = None
                if stop is not None:
                    event = dict(step=stop, choice='eos' if ids[stop] == 151645 else 'equals',
                                 eos=float(weights[stop,151645]), equals=float(weights[stop,equal_ids].double().sum()))
                print(json.dumps(dict(phase=phase, model=model, group=index, length=length, complete=complete,
                                      q_sha256=checksum, first=first, first_mode_mass=float(weights[0].max()),
                                      stop=event, source_sha256=sha(source/path))), flush=True)
                del rows, tokens, past, weights


if __name__ == '__main__':
    if len(sys.argv) == 2:
        replay(int(sys.argv[1]))
    else:
        release = CODE.parent/'release.json'
        if sha(release) != 'f4c4b0c344cefbeb518f0b640f2d7a24b49e64c1ab8e17ad0555165df6027bca':
            raise ValueError('Changed release')
        for file, checksum in read(release)['files'].items():
            if sha(CODE.parent/file) != checksum:
                raise ValueError('Changed policy')
        jobs = []
        for device in range(4):
            env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(device), HF_HUB_OFFLINE='1',
                       OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
            jobs.append(subprocess.Popen([sys.executable,'-Bu',__file__,str(device)], env=env))
        if any([job.wait() for job in jobs]):
            raise RuntimeError('Replay failed')
