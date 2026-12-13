"""Verify long engineering records against g02 probability and production gradient logs."""
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tarfile

FOLDER = Path(__file__).resolve().parent
LOGS = FOLDER.parent/'logs'
PIN = '9e44d9a30c52d6486be0485b4813e32c2aec1981cd1c305771238e04eab91c4c'
PARITY = '9f87f2d4cfcc9c97ef491b29c20b2737febe7278f95b74c3fd617e6ee59e0062'


def verify(archive, table, node, width, arm):
    name = ('Qwen3-0.6B','Qwen3-1.7B')[node]
    base = f'long/node_{node}'
    data = json.load(archive.extractfile(f'{base}/width_{width}/{arm}.json'))
    stats = data['stats']
    norms = [x[0] for x in stats['data'].values()]
    if (data['model'] != name or data['width'] != width or data['arm'] != arm or data['length'] != 1024
            or stats['tensors'] != 310 or len(norms) != 310 or stats['elements'] != (596049920,1720574976)[node]
            or data['prefix_count'] != 56*1023 or not math.isclose(math.hypot(*norms), stats['norm'], rel_tol=1e-12)
            or not all(math.isfinite(x) and x>=0 for x in norms) or stats['norm']<=0
            or not re.fullmatch('[0-9a-f]{64}',data['gradient_sha256'])):
        raise ValueError('Invalid gradient evidence')
    raw = archive.extractfile(f'{base}/g02.log').read().decode(errors='replace').splitlines()
    replay, = [line.split() for line in raw if line.startswith(f'REPLAY {name} {width} ')]
    if data['q_sha256'] != table[name, width] or replay[3] != data['q_sha256']:
        raise ValueError('Mismatched probability replay')
    if arm == 'A':
        forward, = [line.split() for line in raw if line.startswith(f'FORWARD {name} {width} A ')]
        if float(forward[4]) != data['loss']:
            raise ValueError('Changed A loss')
    ooms = [ast.literal_eval(line.split(' ',2)[2]) for line in raw if line.startswith('OOM ')]
    if [x['batch'] for x in ooms] != [8,4] or any('out of memory' not in x['error'] for x in ooms):
        raise ValueError('Unexpected OOM history')
    return [name,width,arm,stats['elements'],stats['norm'],data['elapsed_s'],data['peak_bytes'],
            data['q_sha256'],data['gradient_sha256']]


def main():
    short = LOGS/'g02_parity_short.tar.gz'
    long = LOGS/'g02_kv_1024.tar.gz'
    for path, expected in [(short,PARITY), (long,PIN)]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Archive changed')
    with tarfile.open(short) as first:
        matrix = json.load(first.extractfile('g02/parity/merged/summary.json'))
        table = {(r['model'],r['batch']):r['q_sha256'] for r in matrix if r['length']==1024}
    with tarfile.open(long) as archive:
        for deployed, local in [('prefix-storage','prefix_storage'), ('kv-long','long_probe'),
                                 ('kv-pair','long_pair'), ('queue-pair','queue_pair')]:
            raw = archive.extractfile(f'long/source/gsc06-{deployed}-01.py').read()
            if raw.replace(b'\r\n',b'\n') != (FOLDER/f'{local}.py').read_bytes():
                raise ValueError('Source mismatch')
        result = [verify(archive,table,*condition) for condition in
                  [(0,4,'A'), (0,4,'B'), (1,4,'A'), (1,2,'A')]]
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['model','width','arm','elements','gradient_norm','seconds','peak_bytes','q_sha256','gradient_sha256'])
    writer.writerows(result)


if __name__ == '__main__':
    main()
