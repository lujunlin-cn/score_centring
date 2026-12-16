"""Measure first touch of anonymous CPU storage. The page preference is process-local."""
import argparse
import ctypes
import json
import mmap
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

from probe import ROOT

# linux/prctl.h in the running container.
SET_THP_DISABLE = 41
GET_THP_DISABLE = 42


def process_pages(disable):
    libc = ctypes.CDLL(None, use_errno=True)
    if disable:
        if libc.prctl(SET_THP_DISABLE, 1, 0, 0, 0):
            raise OSError(ctypes.get_errno(), 'Process THP preference rejected')
    active = libc.prctl(GET_THP_DISABLE, 0, 0, 0, 0)
    if active not in (0, 1) or (disable and active != 1):
        raise RuntimeError('THP preference not in effect')
    return active


def touch(size):
    # A new private, anonymous mapping with the same length in each trial.
    before = resource.getrusage(resource.RUSAGE_SELF)
    start = perf_counter()
    with mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                   prot=mmap.PROT_READ | mmap.PROT_WRITE) as pages:
        address = ctypes.addressof(ctypes.c_char.from_buffer(pages))
        ctypes.memset(address, 17, size)
        touched = perf_counter() - start
        if pages[0] != 17 or pages[-1] != 17:
            raise ValueError('Incomplete allocation')
        counters = {}
        rollup = Path('/proc/self/smaps_rollup')
        if rollup.exists():
            for line in rollup.read_text().splitlines():
                if line.startswith(('Rss:', 'AnonHugePages:')):
                    counters[line.split(':')[0]] = int(line.split()[1])
    end = resource.getrusage(resource.RUSAGE_SELF)
    return dict(bytes=size, elapsed_s=touched, system_s=end.ru_stime-before.ru_stime,
                user_s=end.ru_utime-before.ru_utime, minor_faults=end.ru_minflt-before.ru_minflt,
                major_faults=end.ru_majflt-before.ru_majflt, **counters)


def touch_tensor(size):
    import torch
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    torch.zeros(1)
    start = perf_counter()
    before = resource.getrusage(resource.RUSAGE_SELF)
    tensor = torch.empty(size//4, dtype=torch.float32)
    allocated = perf_counter()
    tensor.fill_(17.)
    touched = perf_counter()
    end = resource.getrusage(resource.RUSAGE_SELF)
    if tensor[0].item() != 17. or tensor[-1].item() != 17.:
        raise ValueError('Incomplete allocation')
    fields = {}
    for line in Path('/proc/self/smaps_rollup').read_text().splitlines():
        if line.startswith(('Rss:', 'AnonHugePages:')):
            fields[line.split(':')[0]] = int(line.split()[1])
    return dict(bytes=size, elapsed_s=touched-start, allocate_s=allocated-start, fill_s=touched-allocated,
                system_s=end.ru_stime-before.ru_stime, user_s=end.ru_utime-before.ru_utime,
                minor_faults=end.ru_minflt-before.ru_minflt, major_faults=end.ru_majflt-before.ru_majflt,
                **fields)


def main(name, tensor):
    folder = ROOT/name
    folder.mkdir(exist_ok=False)
    sysfs = Path('/sys/kernel/mm/transparent_hugepage')
    data = {k:(sysfs/k).read_text().strip() for k in ('enabled','defrag','hpage_pmd_size')}
    rows = []
    for index, disable in enumerate((False, True, True, False, False, True)):
        cmd = [sys.executable, '-B', __file__, name, '--measure']
        if tensor:
            cmd.append('--tensor')
        if disable:
            cmd.append('--disable')
        row = json.loads(subprocess.check_output(cmd, timeout=180))
        row['index'] = index
        rows.append(row)
        print('TOUCH', row, flush=True)
        with (folder/f'case_{index}.json').open('x') as stream:
            json.dump(row, stream)
    with (folder/'result.json').open('x') as stream:
        json.dump(dict(config=data, rows=rows), stream)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--disable', action='store_true')
    parser.add_argument('--measure', action='store_true')
    parser.add_argument('--tensor', action='store_true')
    args = parser.parse_args()
    if args.measure:
        option = process_pages(args.disable)
        fn = touch_tensor if args.tensor else touch
        print(json.dumps(dict(disabled=option, page_size=os.sysconf('SC_PAGE_SIZE'), **fn(256*2**20))))
    else:
        main(args.name, args.tensor)
