"""Check the archived confirmation against both original tokenizers on the Ascend host CPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import platform
import socket

from verify_confirmation import (FIRST, G03, GATE, MODELS, ROOT, dataset, digest, require, sha, unpack)
from interfaces import decode, messages


def check_model(node, model, pin, original, snapshot):
    from transformers import AutoTokenizer

    path = Path(pin['path'])
    require(path.name == model, 'Model order changed')
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    meta = json.loads(original[f'data/{model}.json'])
    require(tokenizer.eos_token_id == meta['eos'] == 151645, 'Wrong EOS')
    require(digest(tokenizer.chat_template.encode()) == meta['template_sha256'], 'Changed chat template')
    valid = set(tokenizer.get_vocab().values())
    questions = dataset(original)
    saved = dataset(original, model)
    ids = tokenizer.apply_chat_template([messages('D', row) for row in questions], tokenize=True,
                                         add_generation_prompt=True, enable_thinking=False, return_dict=False)
    require(ids == saved, 'Changed prompt rendering')
    count = 0
    for index, row in enumerate(questions):
        pair = 'pair_0_1' if index < 16 else 'pair_2_3'
        stem = f'{GATE}/node_{node}/reward/{pair}/group_{index:02d}'
        group = json.loads(snapshot[stem + '.json'])
        require(group['semantic_id'] == row['semantic_id'] and group['prompt'] == ids[index], 'Wrong prompt')
        require(len(group['outcomes']) == 8, 'Incomplete group')
        for outcome in group['outcomes']:
            rendered = decode(tokenizer, valid, outcome['tokens'], row)
            require(all(outcome[key] == value for key, value in rendered.items()), 'Token decoding or grading changed')
            count += 1
    return dict(model=model, matched_prompts=len(ids), matched_responses=count,
                eos=tokenizer.eos_token_id, chat_template_sha256=meta['template_sha256'])


def check_input(item):
    path, expected = item
    actual = sha(path)
    require(actual == expected, f'Changed model input {path}')
    return str(path), actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--pin', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    original = unpack('g03_confirmation_a.tar.gz', FIRST)
    snapshot = unpack(args.snapshot, args.pin)
    freeze = json.loads(snapshot['release/gate_freeze_g03.json'])
    require(digest(snapshot['release/gate_freeze_g03.json']) == G03, 'Wrong freeze')
    for name in ('model_pins.json', 'input_pins.json', 'build_data.py', 'interfaces.py', 'countdown.py'):
        require(sha(ROOT/'code'/name) == freeze['files']['code/'+name], f'Changed reader {name}')
    pins = json.loads((ROOT/'code/model_pins.json').read_text())
    files = [(Path(pin['path'])/name, value) for pin in pins for name, value in pin['hashes'].items()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes = dict(pool.map(check_input, files))
        checks = [pool.submit(check_model, i, model, pins[i], original, snapshot) for i, model in enumerate(MODELS)]
        results = [future.result() for future in checks]
    receipt = dict(host=socket.gethostname(), python=platform.python_version(),
                   time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                   device='CPU', workers=8, visible_cpus=len(os.sched_getaffinity(0)),
                   snapshot_sha256=args.pin, freeze_sha256=G03, inputs=hashes, models=results,
                   readers={file: sha(ROOT/file) for file in ('verify_host.py', 'verify_confirmation.py')})
    with args.output.open('x', encoding='utf8') as out:
        json.dump(receipt, out, indent=2)
        out.write('\n')
    print('HOST_VERIFIED', len(hashes), results, flush=True)


if __name__ == '__main__':
    main()
