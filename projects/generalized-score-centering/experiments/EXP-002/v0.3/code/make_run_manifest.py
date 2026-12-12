"""Write a portable manifest for an eight-device preflight run."""
import hashlib
import json
from pathlib import Path
import platform
import sys


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    output, code = map(Path, sys.argv[1:])
    files = {path.name: file_hash(path) for path in sorted(code.glob('*.py'))}
    files['device_plan_8card.json'] = file_hash(code / 'device_plan_8card.json')
    manifest = {
        'status': 'IN_PROGRESS',
        'mode': '8card_preflight_only',
        'python': sys.version,
        'platform': platform.platform(),
        'code': files,
        'device_plan': json.loads((code / 'device_plan_8card.json').read_text()),
        'command': 'launch_8card_preflight.sh',
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
