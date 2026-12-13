"""Complete interrupted validation groups or run the single recorded format retry."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

CODE = Path('/root/work/hajimi2026/releases/gsc04-0e60d21/code')
sys.path.insert(0, str(CODE))
from build_data import CORPUS, MODELS, PROMPT, STORAGE, digest, encode, rows, sha
from reward_gate import check_gradients, generate, summarize
from verify_inputs import verify_inputs

WORK = STORAGE / 'ckpt/exp002-v04/workspaces'
GATE = WORK / 'exp002-v04-2x4-run001-g02'
FORMAT = ('Use each of the numbers {numbers} exactly once to make {target}. '
          'Use only +, -, *, / and parentheses. Output a single line containing just the arithmetic expression. '
          'End immediately after the last operand or closing parenthesis. '
          'Omit the equals sign, target result, explanations, Markdown and XML tags.')


def read(file):
    return json.loads(file.read_bytes())


def save(file, data):
    if file.exists():
        if read(file) != data:
            raise ValueError(f'Existing record differs at {file}')
        return
    partial = file.with_suffix(f'.{os.getpid()}.pending')
    with partial.open('xb') as stream:
        stream.write(encode(data)+b'\n')
        stream.flush()
        os.fsync(stream.fileno())
    partial.rename(file)


def group_paths(folder):
    result = {}
    for path in sorted(folder.glob('pair_*/group_[0-9][0-9].json')):
        index = int(path.stem[-2:])
        pair = 'pair_0_1' if index < 16 else 'pair_2_3'
        if index in result or index >= 32 or path.parent.name != pair:
            raise ValueError(f'Duplicate or misplaced group {path}')
        result[index] = path
    return result


def allow_retry(result):
    if (result['total'] != 256 or result['passed'] or not result['reasons'].get('answer_format')
            or (result['correct'] >= 13 and result['mixed'] >= 7)):
        raise ValueError('No eligible format failure')


def verify_rows(files, name, prompts, questions, width):
    from policy import seed_for
    groups = []
    for i, file in sorted(files.items()):
        item = read(file)
        seeds = [seed_for(2026121102, 'reward', questions[i]['semantic_id'], offset) for offset in range(0, 8, width)]
        if (item['index'] != i or item['model'] != name or item['prompt'] != prompts[i]
                or item['batch'] != width or item['seeds'] != seeds or not 0 <= i < 32):
            raise ValueError(f'Changed validation sample {file}')
        groups.append(item)
    return groups


def run_pair(name, indices, folder, prompts, questions, tokenizer, width, previous, incomplete):
    from policy import load, torch
    valid = set(tokenizer.get_vocab().values())
    sampler, learner = load(name, 0), load(name, 1)
    checked = False
    for i in indices:
        path = folder / f'group_{i:02d}.json'
        if i in previous or path.exists():
            checked |= bool(read(previous.get(i, path))['gradients'])
            continue
        before = time.monotonic()
        row = questions[i]
        outcomes, parts, seeds, error = generate(sampler, tokenizer, valid, prompts[i], row, width)
        group = dict(index=i, model=name, semantic_id=row['semantic_id'], prompt=prompts[i], seeds=seeds,
                     outcomes=outcomes, row_error=error, gradients={}, batch=width)
        rewards = [item['reward'] for item in outcomes]
        old = incomplete / f'group_{i:02d}_before_backward.json'
        if old.exists() and group != read(old):
            raise ValueError('Interrupted trajectory replay differs')
        if not checked and len(set(rewards)) > 1:
            save(folder / f'group_{i:02d}_before_backward.json', group)
            group['gradients'] = check_gradients(learner, prompts[i], parts, rewards, name)
            checked = True
        del parts
        group.update(elapsed_s=time.monotonic()-before, peak_bytes=[torch.npu.max_memory_allocated(d) for d in (0,1)])
        save(path, group)
        print(name, i, 'correct', rewards.count(1), 'seconds', group['elapsed_s'], flush=True)


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument('node', type=int, choices=(0, 1))
    parser.add_argument('mode', choices=('complete', 'format'))
    parser.add_argument('--pair', type=int, choices=(0, 2))
    args = parser.parse_args()
    node, name = GATE/f'node_{args.node}', MODELS[args.node]
    state = read(node/'run_manifest.json')
    if (state['host'] != socket.gethostname() or state['stage'] != 'reward' or state['status'] != 'BLOCKED'
            or 'Reward gate failed' not in state.get('error','') or 'gradient' not in state['passed']):
        raise RuntimeError('Expected a stopped g02 reward gate on the designated host')
    release = CODE.parent/'release.json'
    if sha(release) != 'f4c4b0c344cefbeb518f0b640f2d7a24b49e64c1ab8e17ad0555165df6027bca':
        raise ValueError('Wrong g02 release')
    for file, checksum in read(release)['files'].items():
        if sha(CODE.parent/file) != checksum:
            raise ValueError('Changed g02 code')
    os.chdir(CORPUS)
    data = CORPUS/'data'
    verify_inputs(data)
    from transformers import AutoTokenizer
    info = read(data/'weights.json')[name]
    tokenizer = AutoTokenizer.from_pretrained(info['path'], local_files_only=True)
    if tokenizer.eos_token_id != 151645 or digest(tokenizer.chat_template.encode()) != read(data/f'{name}.json')['template_sha256']:
        raise ValueError('Unexpected post-training template')
    questions = rows(data/'validation.jsonl')[:32]
    original = rows(data/f'{name}_validation.jsonl')[:32]
    width = state['verified_microbatch'][name]
    if width != 1:
        raise ValueError('Unexpected g02 microbatch')
    first = group_paths(node/'reward')
    supplement = WORK/'run001-g02-complete'/node.name
    folder = WORK/f'run001-g02-{args.mode}'/node.name
    folder.mkdir(parents=True, exist_ok=True)
    prompts = original
    previous = first
    if args.mode == 'format':
        added = group_paths(supplement)
        if set(added) & set(first):
            raise ValueError('Duplicated first-round observations')
        groups = verify_rows({**first, **added}, name, original, questions, width)
        baseline = summarize(name, groups, questions, tokenizer)
        allow_retry(baseline)
        first = {**first, **added}
        messages = [[dict(role='user', content=FORMAT.format(numbers=', '.join(map(str, r['numbers'])),
                                                              target=r['target']))] for r in questions]
        prompts = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                 enable_thinking=False, return_dict=False)
        if len(prompts) != 32 or max(map(len, prompts)) > 512 or min(map(len, prompts)) < 1:
            raise ValueError('Invalid retry prompts')
        previous = {}
    if args.pair is not None:
        key = f'pair_{args.pair}_{args.pair+1}'
        pair_folder = folder/key
        pair_folder.mkdir(exist_ok=True)
        start = 0 if args.pair == 0 else 16
        incomplete = node/'reward'/key if args.mode == 'complete' else pair_folder
        run_pair(name, range(start, start+16), pair_folder, prompts, questions, tokenizer, width, previous, incomplete)
        return
    with (folder/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        text = FORMAT if args.mode == 'format' else PROMPT
        save(folder/'run_manifest.json', dict(model=name, host=socket.gethostname(), mode=args.mode, width=width,
             release=sha(release), script=sha(Path(__file__)), parent=sha(node/'run_manifest.json'),
             prompt=text, prompt_sha256=digest(text.encode()), seed=2026121102, purpose='reward',
             semantic_ids=[row['semantic_id'] for row in questions], prompts_sha256=digest(encode(prompts)),
             original_groups={str(i):sha(f) for i,f in sorted(first.items())}, training_updates=0))
        save(folder/'prompts.json', prompts)
        jobs = []
        for pair in (0, 2):
            start = pair*8
            done = set(previous) | set(group_paths(folder))
            if set(range(start, start+16)) <= done:
                continue
            devices = f'{pair},{pair+1}'
            env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=devices, EXP002_PAIR=devices,
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
            with (folder/f'pair_{pair}_{time.time_ns()}.log').open('xb') as log:
                jobs.append(subprocess.Popen([sys.executable, '-Bu', __file__, str(args.node), args.mode,
                                               '--pair', str(pair)], env=env, stdout=log, stderr=subprocess.STDOUT))
        try:
            while any(job.poll() is None for job in jobs):
                if any(job.poll() not in (None, 0) for job in jobs):
                    raise RuntimeError('Validation worker failed')
                time.sleep(2)
            if any(job.returncode for job in jobs):
                raise RuntimeError('Validation worker failed')
        finally:
            for job in jobs:
                if job.poll() is None:
                    job.terminate()
                    job.wait()
        additions = group_paths(folder)
        if set(additions) & set(previous):
            raise ValueError('Duplicate group')
        groups = verify_rows({**previous, **additions}, name, prompts, questions, width)
        result = summarize(name, groups, questions, tokenizer)
        save(folder/'summary.json', result)
        print(json.dumps(result), flush=True)
        if not result['passed']:
            raise SystemExit(3)


if __name__ == '__main__':
    main()
