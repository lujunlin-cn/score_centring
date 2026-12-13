"""Replay the frozen validation templates, rewards and seed schedule from recorded groups."""
from collections import Counter
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, '/root/work/hajimi2026/releases')
sys.path.insert(0, '/root/work/hajimi2026/releases/gsc04-0e60d21/code')
from build_data import CORPUS, MODELS, PROMPT, STORAGE, digest, encode, rows, sha
from reward_continue import FORMAT, group_paths, read
from countdown import score
from policy import seed_for
from reward_gate import decode_outcome, summarize
from transformers import AutoTokenizer
from verify_inputs import verify_inputs

data = CORPUS / 'data'
workspace = STORAGE / 'ckpt/exp002-v04/workspaces'
gate = workspace / 'exp002-v04-2x4-run001-g02'
phase = sys.argv[1]
if phase not in ('first', 'format'):
    raise ValueError('Expected first or format')
script = Path('/root/work/hajimi2026/releases/reward_continue.py')
if (sha(script) != '0be5d5095271a4ca3699b87c45ac913b382c1f2e0a81ea637afb0c8bd2e38f3a'
        or digest(FORMAT.encode()) != '57e0c8d20d090a1c8c68175c3d024b718df89b36f7ed92fa414c8607c639e787'):
    raise ValueError('Changed continuation or prompt')
text = PROMPT if phase == 'first' else FORMAT
sources = []
if phase == 'first':
    sources = [gate, workspace/'run001-g02-complete', workspace.parent/'supervision/run001-g02-formal']
else:
    sources = [workspace/'run001-g02-format', workspace/'run001-g02-format-worker.log']
records = []
verify_inputs(data)
questions = rows(data/'validation.jsonl')[:32]
weights = json.loads((data/'weights.json').read_bytes())
for index, model in enumerate(MODELS):
    node = gate / f'node_{index}'
    metadata = json.loads((data/f'{model}.json').read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(weights[model]['path'], local_files_only=True)
    messages = [[dict(role='user', content=text.format(numbers=', '.join(map(str, row['numbers'])),
                                                          target=row['target']))] for row in questions]
    prompts = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                             enable_thinking=False, return_dict=False)
    if ((phase == 'first' and prompts != rows(data/f'{model}_validation.jsonl')[:32]) or tokenizer.eos_token_id != 151645
            or digest(tokenizer.chat_template.encode()) != metadata['template_sha256']):
        raise ValueError('Different template, rendered prompt or EOS')
    for row in questions:
        for key in ('reference', 'proof'):
            if score(row[key], row['numbers'], row['target']) != (1, 'correct'):
                raise ValueError('Ground truth rejected')
    vocabulary = set(tokenizer.get_vocab().values())
    groups, examples, classes = [], {}, Counter()
    original = group_paths(node/'reward')
    extra = group_paths(workspace/'run001-g02-complete'/node.name)
    if original.keys() & extra.keys():
        raise ValueError('Duplicate groups across first-round sources')
    first = {**original, **extra}
    mode = 'complete' if phase == 'first' else 'format'
    folder = workspace/f'run001-g02-{mode}'/node.name
    files = first if phase == 'first' else group_paths(folder)
    if set(first) != set(range(32)) or set(files) != set(range(32)):
        raise ValueError('Incomplete round')
    if extra or phase == 'format':
        manifest = read(folder/'run_manifest.json')
        parent = original if phase == 'first' else first
        expected = dict(model=model, mode=mode, width=1, script=sha(script), parent=sha(node/'run_manifest.json'),
                        host=read(node/'run_manifest.json')['host'], purpose='reward', seed=2026121102,
                        prompt=text, prompt_sha256=digest(text.encode()), prompts_sha256=digest(encode(prompts)),
                        original_groups={str(i):sha(f) for i, f in parent.items()}, training_updates=0,
                        semantic_ids=[r['semantic_id'] for r in questions], release=sha(script.parent/'gsc04-0e60d21/release.json'))
        if manifest != expected or prompts != read(folder/'prompts.json'):
            raise ValueError('Continuation identity or rendered input mismatch')
    for number, path in sorted(files.items()):
        group = json.loads(path.read_bytes())
        idx = group['index']
        row = questions[idx]
        seeds = [seed_for(2026121102, 'reward', row['semantic_id'], i) for i in range(0, 8, group['batch'])]
        if (idx != number or group['batch'] != 1 or group['prompt'] != prompts[idx] or group['seeds'] != seeds or group['model'] != model
                or group['semantic_id'] != row['semantic_id'] or len(group['outcomes']) != 8):
            raise ValueError('Group provenance mismatch')
        before = path.with_name(path.stem+'_before_backward.json')
        if group['gradients'] or before.exists():
            expected = {k:v for k,v in group.items() if k not in ('elapsed_s', 'peak_bytes')}
            if not group['gradients'] or read(before) != dict(expected, gradients={}):
                raise ValueError('Pre-backward token, q or reward mismatch')
        counts = Counter()
        for lane, item in enumerate(group['outcomes']):
            decoded = decode_outcome(tokenizer, vocabulary, item['tokens'], row)
            if any(item[k] != v for k, v in decoded.items()):
                raise ValueError('Inconsistent response')
            counts[item['reason']] += 1
            examples.setdefault(item['reason'], dict(group=idx, lane=lane, numbers=row['numbers'],
                                                    target=row['target'], text=item['text'][:180]))
        classes.update(counts)
        records.append(dict(model=model, group=idx, path=str(path.relative_to(workspace)), sha256=sha(path),
                            counts=counts, gradients=group['gradients'], row_error=group['row_error']))
        groups.append(group)
    result = summarize(model, groups, questions, tokenizer)
    saved = read(folder/'summary.json') if extra or phase == 'format' else read(node/'reward/summary.json')[model]
    if saved != result:
        raise ValueError('Summary differs from recomputation')
    summary = dict(model=model, templates=len(prompts), reference_checks=len(questions)*2,
                   groups=len(groups), classes=classes, examples=examples, summary=result)
    records.append(summary)
    print(json.dumps(summary), flush=True)

target = Path('/root/work/hajimi2026/releases')/f'run001-g02-{phase}.tar.gz'
with tarfile.open(target, 'x:gz') as archive:
    for source in sources:
        if not source.exists():
            raise FileNotFoundError(source)
        archive.add(source, arcname=source.name)
    import io
    payload = encode(records)+b'\n'
    info = tarfile.TarInfo('verification.json')
    info.size = len(payload)
    archive.addfile(info, io.BytesIO(payload))
print(target.name, target.stat().st_size, sha(target))
