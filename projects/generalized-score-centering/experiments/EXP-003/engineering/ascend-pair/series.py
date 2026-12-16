"""Run the paired pressure tests in fresh interpreters, failing closed at each barrier."""
from pathlib import Path
import subprocess
import sys
from time import time

from probe import ROOT


def run(name, mode, reference=None):
    script = Path(__file__).with_name('paired_step.py')
    command = [sys.executable, '-Bu', str(script), name, mode]
    if reference:
        command += ['--reference', reference]
    print('BEGIN', time(), name, mode, flush=True)
    with (ROOT/f'{name}.log').open('xb') as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    print('END', time(), name, flush=True)


if __name__ == '__main__':
    stem = sys.argv[1]
    if len(sys.argv) == 3:
        run(stem+'opt', 'process', sys.argv[2])
        run(stem+'ref', 'thread', stem+'opt')
    else:
        run(stem+'ref', 'thread')
        run(stem+'opt', 'process', stem+'ref')
    run(stem+'reload', 'restore', stem+'opt')
