"""Snapshot the public model implementation and active framework limits on the host."""
from pathlib import Path
import inspect
import os
import platform
import sys

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='6', HF_HUB_OFFLINE='1')
from transformers.models.qwen3 import modeling_qwen3 as qwen
import torch
import torch_npu

for cls in (qwen.Qwen3Model, qwen.Qwen3DecoderLayer, qwen.Qwen3ForCausalLM):
    print(inspect.getsource(cls.forward))
print('HOST', platform.machine(), len(os.sched_getaffinity(0)))
for name in ('cpu/cpu.cfs_quota_us', 'cpu/cpu.cfs_period_us', 'memory/memory.limit_in_bytes',
             'memory/memory.usage_in_bytes', 'cpu/cpu.stat'):
    path = Path('/sys/fs/cgroup')/name
    if path.exists():
        print(name, path.read_text())
print(torch.__config__.parallel_info())
print('PROCESS', torch.get_num_threads(), torch.get_num_interop_threads())
print('CPU_LIST', sorted(os.sched_getaffinity(0)))
print('BLAS', torch.__config__.show())
print('DATA_TYPE', torch.get_default_dtype())
for node in Path('/sys/devices/system/node/').glob('node[0-9]*'):
    print(node.name, (node/'cpulist').read_text())
