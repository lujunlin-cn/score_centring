"""Bundle a fresh two-NPU engineering release and submit it with hx from Windows."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import zlib

HERE = Path(__file__).resolve().parent
STORE = ['checkpoints.py', 'policy_storage.py', 'model_layout.py', 'learner_state.py']
PROBE = ['probe.py', 'fast_learner.py']
STAGES = PROBE + ['layer14.py', 'sampler14.py', 'kv_five.py', 'qwen3_14b_pins.json', 'chain14.py']
FILES = {
    'series': PROBE + ['paired_step.py'],
    'six17': PROBE + ['paired_step.py', 'host_pages.py'],
    'restart_six17': PROBE + ['paired_step.py', 'host_pages.py', 'six17.py', 'resume17.py'],
    'rolling_six17': PROBE + ['paired_step.py', 'host_pages.py', 'six17.py', 'resume17.py'],
    'gram_six17': PROBE + ['six17.py', 'host_pages.py', 'gram_probe.py', 'gram_timing.py',
                           'frozen_blocks.py', 'host_gram.py'],
    'series17': PROBE + ['paired_step.py', 'resume17.py', 'check_series.py'],
    'check_series': PROBE + ['gram_probe.py', 'gram_timing.py', 'parity17.py', 'frozen_blocks.py', 'host_gram.py'],
    'gram_timing': PROBE + ['gram_probe.py', 'frozen_blocks.py', 'host_gram.py', 'check_series.py'],
    'solo_gram': PROBE + ['gram_probe.py', 'frozen_blocks.py', 'host_gram.py', 'gram_timing.py', 'check_series.py'],
    'prefix14': STAGES + ['check_series.py'],
    'series14': STAGES + ['check_series.py', 'stage14.py', 'paired14.py', 'restore14.py'],
    'chain14': STAGES,
    'layer14': STAGES,
    'sampler14': ['probe.py', 'qwen3_14b_pins.json'],
    'compare': PROBE,
    'gram_probe': PROBE,
    'parity17': PROBE + ['frozen_blocks.py'],
    'communication': ['probe.py'],
    'hash_probe': ['probe.py', 'check_series.py'],
    'host_pages': ['probe.py'],
    'precision_eval': ['probe.py', 'kv_five.py'],
    'inventory': ['qwen3_14b_pins.json'],
    'probe': [],
}


def sources(entry):
    files = [HERE / name for name in dict.fromkeys([entry+'.py', *FILES[entry]])]
    files.extend(HERE.parent / name for name in STORE)
    if entry == 'precision_eval':
        root = Path.home()/'.codex/skills/ascend/skills/triton-operator-precision-eval/scripts'
        helper = root/'test_common.py'
        if hashlib.sha256(helper.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != (
                '8cf075c5214e1f623d29c238030b8827cf8d5664c7067e6c0e02c47b0e69f171'):
            raise ValueError('Wrong Ascend precision helper')
        files.append(helper)
    return {f.name: f.read_text(encoding='utf-8') for f in files}


def bundle(entry, label, *, small_pages=False):
    if not re.fullmatch('[a-z][a-z0-9-]{1,39}', label):
        raise ValueError('Choose a fresh lowercase ID')
    files = sources(entry)
    if small_pages:
        files['host_pages.py'] = (HERE/'host_pages.py').read_text(encoding='utf-8')
    raw = json.dumps(files, sort_keys=True).encode()
    payload = base64.b64encode(zlib.compress(raw, 9)).decode()
    checksum = hashlib.sha256(raw).hexdigest()
    deployment = f"release = Path('/root/work/hajimi2026/gsc-opt2-20261215/releases/{label}')"
    if entry == 'rolling_six17':
        # A platform retry can reuse the exact submission script, including its label.
        deployment = ("import uuid\nrelease = Path('/root/work/hajimi2026/gsc-opt2-20261215/"
                      f"rolling-releases/{label}') / uuid.uuid4().hex")
    return f"""from pathlib import Path
import base64, hashlib, json, os, sys, zlib
{deployment}
raw = zlib.decompress(base64.b64decode({payload!r}))
if hashlib.sha256(raw).hexdigest() != '{checksum}':
    raise ValueError('Changed source archive')
release.mkdir(parents=True, exist_ok=False)
for name, body in json.loads(raw).items():
    if Path(name).name != name:
        raise ValueError('Invalid file name')
    (release/name).write_text(body, encoding='utf-8')
os.environ['GSC_OPT_SMALL_PAGES'] = '{int(small_pages)}'
os.execv(sys.executable, [sys.executable, '-Bu', str(release/'{entry}.py'), *sys.argv[1:]])
""".encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', default='gsc-opt2')
    parser.add_argument('--small-pages', action='store_true', help='Disable THP only in the new worker processes')
    parser.add_argument('--check', action='store_true', help='Compile the bundle locally and print its digest')
    parser.add_argument('entry', choices=FILES)
    parser.add_argument('label')
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    source = bundle(args.entry, args.label, small_pages=args.small_pages)
    compile(source, 'hx_release.py', 'exec')
    expected = hashlib.sha256(source).hexdigest()
    request = 'gsc-opt2-' + args.label
    if args.check:
        print(json.dumps(dict(script_sha256=expected, request_id=request, bytes=len(source))))
        return 0
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder)/'hx_release.py'
        target.write_bytes(source)
        cmd = ['hx', '--profile', args.profile, 'submit', '--json', '--request-id', request,
               '--file', str(target), '--', args.label, *args.arguments]
        response = subprocess.run(cmd, stdout=subprocess.PIPE)
    if response.returncode:
        print(f'Check hx --profile {args.profile} status --request-id {request} --json before retrying')
        print(response.stdout.decode('utf8', errors='replace'))
        return response.returncode
    job = json.loads(response.stdout)['data']
    if job['request_id'] != request or job['script_sha256'] != expected:
        raise RuntimeError('Job receipt mismatch')
    print(json.dumps({k:job[k] for k in ('request_id','job_id','state','script_sha256','instance')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
