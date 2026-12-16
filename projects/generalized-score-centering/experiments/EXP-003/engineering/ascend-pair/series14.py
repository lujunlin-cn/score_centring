"""Gate the paired 14B engineering update on an independent, complete prefix test."""
import argparse
import json

from check_series import execute, wait_for
from probe import ROOT


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--after')
    parser.add_argument('--gate', required=True)
    parser.add_argument('--reference')
    args = parser.parse_args()
    if args.after:
        wait_for(args.after)
    gate = json.loads((ROOT/args.gate/'done.json').read_bytes())
    if (gate['tolerance'] != 0.015625 or len(gate['rows']) != 4
            or {(row['length'], row['arm']) for row in gate['rows']} != {(n, a) for n in (3, 8) for a in 'AB'}
            or not all(0 <= row['rel_l2'] <= 0.015625 and row['elements'] == 14_768_307_200
                       and row['tensors'] == 443 for row in gate['rows'])):
        raise RuntimeError('Check both arms against both independent short prefixes')
    extra = ['--reference', args.reference] if args.reference else []
    execute('paired14.py', args.name, *extra)
    execute('restore14.py', args.name+'reload', args.name)
