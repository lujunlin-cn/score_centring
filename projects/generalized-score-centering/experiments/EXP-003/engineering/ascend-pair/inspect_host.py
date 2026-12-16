"""Read-only inspection of the two-card development environment."""
from importlib import metadata
from pathlib import Path
import os
import platform
import shutil
import subprocess
import sys


def main():
    print(platform.node(), sys.version, sys.executable, os.cpu_count())
    for path in ('/root/work', '/root/work/filestorage', '/tmp', '/dev/shm'):
        print(path, shutil.disk_usage(path))
    for path in ('/root/work/hajimi2026/releases', '/root/work/filestorage/models',
                 '/root/work/filestorage/datasets/exp002-countdown-v0.6/data',
                 '/usr/local/Ascend', '/opt'):
        folder = Path(path)
        print(path, sorted(p.name for p in folder.iterdir())[:50] if folder.is_dir() else 'absent')
    for lib in ('torch', 'torch-npu', 'transformers', 'triton', 'triton-ascend', 'verl', 'numpy'):
        try:
            print(lib, metadata.version(lib))
        except metadata.PackageNotFoundError:
            print(lib, 'absent')
    for flag in ('memory.max', 'cpu.max'):
        file = Path('/sys/fs/cgroup') / flag
        if file.exists():
            print(flag, file.read_text().strip())
    subprocess.run(['npu-smi', 'info', '-m'], check=True)
    subprocess.run(['npu-smi', 'info'], check=True)
    import torch
    import torch_npu
    print(torch.__version__, torch_npu.__version__, torch.npu.is_available(), torch.npu.device_count())


if __name__ == '__main__':
    main()
