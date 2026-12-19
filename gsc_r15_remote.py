from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys

src, dst_name, seed = sys.argv[1:4]
src = Path(src)
dst = Path(dst_name)
if dst.exists():
    raise SystemExit(f'destination exists: {dst}')
shutil.copytree(src, dst)
p = dst / 'r5.py'
s = p.read_text(encoding='utf-8')
old = 'row_error = (q[:max_length].sum(-1, dtype=torch.float64) - 1).abs().tolist()'
new = ('row_errors = (q[:max_length].sum(-1, dtype=torch.float64) - 1).abs().tolist()\n'
       '        row_error = max(max(float(value) for value in row) for row in row_errors)')
if old not in s:
    raise SystemExit('missing row error pattern')
s = s.replace(old, new, 1)
s = s.replace('for row in row_error]', 'for row in row_errors]', 1)
s = s.replace('for _ in row_error]', 'for _ in row_errors]', 1)
s = s.replace('rng=dict(streams=streams),', 'rng=dict(torch=str(torch.__version__), streams=streams),', 1)
p.write_text(s, encoding='utf-8')
launch = dst / 'launch_r11_seed.sh'
text = launch.read_text(encoding='utf-8')
text = text.replace('launch_r11_seed.sh', 'launch_r15_seed.sh')
text = text.replace('manifest["revision"] != "r11"', 'manifest["revision"] != "r15"')
text = text.replace('Unexpected R7 identity', 'Unexpected R15 identity')
text = text.replace('R7 release digest mismatch', 'R15 release digest mismatch')
text = text.replace('R7_SEED_PREFLIGHT', 'R15_SEED_PREFLIGHT')
launch.unlink()
new_launch = dst / 'launch_r15_seed.sh'
new_launch.write_text(text, encoding='utf-8')
manifest = json.loads((dst / 'release.json').read_text(encoding='utf-8'))
manifest['revision'] = 'r15'
manifest['files'].pop('launch_r11_seed.sh', None)
manifest['files']['launch_r15_seed.sh'] = hashlib.sha256(new_launch.read_bytes()).hexdigest()
manifest['files']['r5.py'] = hashlib.sha256(p.read_bytes()).hexdigest()
raw = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
(dst / 'release.json').write_bytes(raw)
digest = hashlib.sha256(raw).hexdigest()
print('R13_RELEASE', digest, flush=True)
subprocess.run(['bash', str(new_launch), digest, seed, '--root', '/root/work/filestorage/ckpt/exp002-v15-r15'], check=True)
