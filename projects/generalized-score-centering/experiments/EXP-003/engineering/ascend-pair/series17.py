"""Verify that a restarted learner produces the same *next* real gradient and state."""
import argparse
import json

from check_series import execute, wait_for
from probe import ROOT


def main(name):
    intact, resumed = name+'intact', name+'resumed'
    execute('resume17.py', intact, intact, '2')
    execute('resume17.py', name+'first', resumed, '1', intact)
    execute('resume17.py', name+'next', resumed, '2', intact)
    def record(run, step):
        return json.loads((ROOT/run/f'step_{step}.json').read_bytes())

    for n, attempt in ((1, name+'first'), (2, name+'next')):
        original, restored = record(intact, n), record(attempt, n)
        if (original['keys'] != restored['keys'] or original['stats'] != restored['stats'] or
                any(original['updates'][a][k] != restored['updates'][a][k]
                    for a in 'AB' for k in ('grad_sha256', 'update'))):
            raise RuntimeError('Different trajectory or paired update')
        print('VERIFIED', n, original['total_s'], restored['total_s'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--after')
    options = parser.parse_args()
    if options.after:
        wait_for(options.after)
    main(options.name)
