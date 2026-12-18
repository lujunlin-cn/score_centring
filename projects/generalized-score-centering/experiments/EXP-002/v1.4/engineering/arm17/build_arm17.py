"""Package the isolated 1.7B engineering entry. This builder has no submission path."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib

HERE = Path(__file__).resolve().parent
EXP2 = HERE.parents[2]
ENG3 = EXP2.parent / 'EXP-003' / 'engineering'
PAIR = ENG3 / 'ascend-pair'
SOURCES = {
    HERE: ('arm17.py', 'state17.py', 'report17.py'),
    ENG3: ('checkpoints.py', 'learner_state.py', 'policy_storage.py', 'model_layout.py'),
    PAIR: ('probe.py', 'paired_step.py', 'fast_learner.py', 'host_pages.py', 'six17.py', 'resume17.py'),
}


def history():
    """Bind the 2026-12-16 regression references independently of a live deployment."""
    runs = PAIR / 'runs' / '20261216'
    expected = {'six17a': 'b57c56f2ba53aca844b6aed283db0349aff015bed243c2b407c740cae7ec0b93',
                'restart17a': '1eace596f07296f88bbcc248e3cc8deada10782fd40357f3b58317c0bfec3c58'}
    historical = []
    for label, checksum in expected.items():
        data = (runs / label / 'result.json').read_bytes()
        if sha256(data).hexdigest() != checksum:
            raise ValueError(f'Changed engineering reference: {label}')
        historical.append(json.loads(data)['pairs'])
    result = {}
    for first, last in zip(*historical, strict=True):
        if first['seed'] != last['seed'] or first['pair'] != last['pair']:
            raise ValueError('Mismatched pair in the source records')
        branch = first['updates']['A']
        second = last['step_2']
        result[str(first['seed'])] = [
            dict(stats=first['stats'], grad_sha256=branch['grad_sha256'], update=branch['update']),
            dict(stats=second['stats'], trace_sha256=second['trace_sha256'], **second['arms']['A']),
        ]
    return dict(sources=expected, steps=result)


def sources():
    files = {}
    for folder, names in SOURCES.items():
        for name in names:
            if name in files:
                raise ValueError(f'Duplicate module {name}')
            source = (folder / name).read_text(encoding='utf-8')
            compile(source, name, 'exec')
            files[name] = source
    files['previous.json'] = json.dumps(history(), sort_keys=True, separators=(',', ':'))
    return files


def bundle():
    raw = json.dumps(sources(), sort_keys=True, separators=(',', ':')).encode()
    checksum = sha256(raw).hexdigest()
    payload = base64.b64encode(zlib.compress(raw, 9)).decode('ascii')
    script = f"""from hashlib import sha256
import base64
import json
import os
from pathlib import Path
import sys
import uuid
import zlib

data = zlib.decompress(base64.b64decode({payload!r}))
if sha256(data).hexdigest() != {checksum!r}:
    raise ValueError('Corrupt engineering source bundle')
release = Path('/root/work/hajimi2026/releases/exp002-v14-arm17') / uuid.uuid4().hex
release.mkdir(parents=True, exist_ok=False)
for name, body in json.loads(data).items():
    if Path(name).name != name or name in ('.', '..'):
        raise ValueError('Invalid engineering module name')
    (release / name).write_bytes(body.encode('utf-8'))
os.environ.update(GSC_ARM17_BUNDLE={checksum!r}, GSC_OPT_SMALL_PAGES='1')
os.execv(sys.executable, [sys.executable, '-Bu', str(release / 'arm17.py'), *sys.argv[1:]])
"""
    compile(script, 'arm17_bundle.py', 'exec')
    return script.encode(), checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--output', type=Path, help='new standalone Python file')
    target.add_argument('--check', action='store_true', help='rebuild and compile without writing')
    args = parser.parse_args()
    script, checksum = bundle()
    if args.output:
        with args.output.open('xb') as stream:
            stream.write(script)
    print(json.dumps(dict(script_sha256=sha256(script).hexdigest(), source_sha256=checksum,
                          bytes=len(script)), sort_keys=True))


if __name__ == '__main__':
    main()
