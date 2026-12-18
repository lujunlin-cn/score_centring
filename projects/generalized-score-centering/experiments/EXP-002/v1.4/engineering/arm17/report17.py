"""Verify sealed engineering steps on CPU and summarize the per-pair measurements."""
from concurrent.futures import ThreadPoolExecutor
import csv
from io import StringIO
import math
import os
from pathlib import Path
import re
import uuid

from checkpoints import digest, encoded, file_hash, publish, read, sync_dir
from state17 import PAIRS, SEEDS, store_for, verified_pair


def snapshot(path, data):
    """Atomically replace only the derived views. All evidence is append-only."""
    if path.exists() and path.read_bytes() == data:
        return
    temp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    with temp.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    sync_dir(path.parent)


def attempt_path(root, name):
    if not re.fullmatch('[a-f0-9]{32}', name):
        raise ValueError('Invalid attempt ID')
    path = root / 'logs' / name
    if path.resolve() != path:
        raise ValueError('Redirected attempt directory')
    return path


def stage_result(root, identity, stage):
    result = read(root / f'{stage}.json')
    folder = attempt_path(root, result['attempt'])
    request = read(folder / 'run_manifest.json')
    if (result != read(folder / 'result.json') or result['phase'] != stage or request['phase'] != stage
            or result['identity_sha256'] != digest(identity) or request['identity_sha256'] != digest(identity)
            or request['scripts'] != identity['scripts'] or request['release'] != identity['release']
            or not 0 < result['wall_s'] < math.inf or result['finished'] > identity['deadline']):
        raise ValueError('Invalid phase timing or release receipt')
    for slot, (seed, row) in enumerate(zip(SEEDS, result['pairs'], strict=True)):
        subdir = folder / f'pair_{slot}'
        env = read(subdir / 'environment.json')
        if (row != read(subdir / 'result.json') or row['seed'] != seed or row['phase'] != stage
                or env['seed'] != seed or env['visible'] != PAIRS[slot] or not env['deterministic']
                or env['release'] != identity['release'] or env['process_thp_disabled'] != 1):
            raise ValueError(f'Different engineering pair {slot}')
        if stage == 'continuous':
            expected = [file_hash(subdir / f'step_{i}.json') for i in (1, 2)]
        else:
            store = store_for(root, identity, slot)
            expected = [read(store.folder(i) / 'seal.json') for i in range(1, 2 if stage == 'first' else 3)]
        if row['proof'] != expected or row['target'] != len(expected):
            raise ValueError('Step digest missing from phase receipt')
    return result


def metrics(root, identity, phases):
    output = StringIO(newline='')
    table = csv.writer(output, lineterminator='\n')
    table.writerow(('phase', 'seed', 'pair', 'step', 'valid_tokens', 'correct', 'mixed_groups',
                    'empty_streak', 'grad_norm', 'post_clip_norm', 'delta_l2', 'bf16_changes',
                    'compute_s', 'write_s', 'elapsed_s', 'startup_s', 'restore_s', 'replay_s',
                    'peak_sampler_bytes', 'peak_learner_bytes', 'peak_host_rss_bytes'))
    for stage, result in phases.items():
        for slot, seed in enumerate(SEEDS):
            store = store_for(root, identity, slot)
            for step in {'first': (1,), 'resume': (2,), 'continuous': (1, 2)}[stage]:
                if stage == 'continuous':
                    folder = attempt_path(root, result['attempt']) / f'pair_{slot}'
                    data = read(folder / f'step_{step}.json')
                else:
                    data = read(store.folder(step) / 'trace.json')
                    folder = attempt_path(root, data['attempt']) / f'pair_{slot}'
                stats = data['stats']
                update = data['updates']['A']['update']
                measured = folder / f'timing_{step}.json'
                timing = read(measured) if measured.exists() else {}
                recovery = data['recovery_times']
                startup = None if stage == 'continuous' and step == 2 else data['startup_s']
                table.writerow((stage, seed, PAIRS[slot], step, stats['valid_tokens'], stats['correct'],
                                stats['mixed_groups'], stats['empty_streak'], update['norm'],
                                update['post_clip_norm'], update['delta_l2'], update['bf16_changes'],
                                data['compute_s'], timing.get('save_s'), timing.get('elapsed_s'), startup,
                                recovery.get('reload_s'), recovery.get('replay_s'),
                                *data['peak_hbm_bytes'], data['peak_rss_bytes']))
    return output.getvalue().encode()


def report(root, identity, status, *, reason=None, proof=None):
    phases = {s: read(root / f'{s}.json') for s in ('first', 'resume', 'continuous')
              if (root / f'{s}.json').exists()}
    data = metrics(root, identity, phases)
    snapshot(root / 'metrics.csv', data)
    manifest = dict(status=status, identity=identity, phases=phases, reason=reason,
                    metrics_sha256=file_hash(root / 'metrics.csv'),
                    verification_sha256=digest(proof) if proof else None)
    lines = ['# Qwen3-1.7B 普通分数 A 臂工程核验', '',
             f"**{status}** · {root.name} · author_smoke[0] · 3 对 910B2", '',
             '每种子同一工程题使用 16 组随机键，8 个回答组成一组，8 组组成一步。'
             '第一步退出，第二步由全新进程重载和重放，另起进程连续运行两步。', '',
             '| 阶段 | 三对并发墙钟秒 | 尝试目录 |', '|---|---:|---|']
    for stage, result in phases.items():
        lines.append(f"| {stage} | {result['wall_s']:.3f} | logs/{result['attempt']} |")
    if reason:
        lines.extend(['', f'本次中止原因为 {reason}。'])
    if proof:
        lines.extend(['', '| 种子 | 步 | 正确 / 64 | 混合组 / 8 | 有效 token | 梯度范数 | FP32 位移 |',
                      '|---:|---:|---:|---:|---:|---:|---:|'])
        for pair in proof['pairs']:
            for step, sig in enumerate(pair['steps'], 1):
                stats, update = sig['stats'], sig['update']
                lines.append(f"| {pair['seed']} | {step} | {stats['correct']} | {stats['mixed_groups']} | "
                             f"{stats['valid_tokens']} | {update['norm']:.9g} | {update['delta_l2']:.9g} |")
        lines.extend(['', '所有恢复进程重放了上一步 8 组，逐组核对概率、随机流、奖励、优势和轨迹。'
                      '两条路径的梯度、FP32 主参数、BF16 投影及优化器摘要逐步一致。'
                      'CPU 在每个种子的每一步重新读取 A_000.pt，核对参数布局、总数、文件 SHA-256、绑定值、SGD 超参数、FP32 master、BF16 投影、优化器和 8 组 RNG 状态。', '',
                      '2026-12-16 旧工程记录与本次 A 的逐字段差异见 complete.json 的 previous_differences。'])
    lines.extend(['', 'metrics.csv 按种子列出分阶段时长和峰值。连续对照只写收据。'
                  '若封条已落盘而计时收据缺失，写盘与整步秒数留空。'
                  '各阶段墙钟包含启动和退出。失败尝试、空闲与调度时间另按平台分配记录计费。', ''])
    snapshot(root / 'report.md', '\n'.join(lines).encode('utf-8'))
    snapshot(root / 'run_manifest.json', encoded(manifest))


def finish(root, identity, previous_path):
    """No device access. Always rehash the two checkpoints for each seed."""
    previous = read(previous_path)
    try:
        phases = {s: stage_result(root, identity, s) for s in ('first', 'resume', 'continuous')}
        with ThreadPoolExecutor(3) as pool:
            jobs = [pool.submit(verified_pair, root, identity, slot, phases['continuous']['attempt'], previous)
                    for slot in range(3)]
            pairs = [job.result() for job in jobs]
        for i in range(2):
            if len({p['steps'][i]['stats']['q_sha256'] for p in pairs}) != 3:
                raise ValueError('Shared behavior stream across seed pairs')
        summary = dict(identity_sha256=digest(identity), pairs=pairs, source=previous['sources'],
                       phase_sha256={k: digest(v) for k, v in phases.items()})
        publish(root / 'complete.json', summary)
        report(root, identity, 'COMPLETE', proof=summary)
        print('VERIFIED', root, digest(summary), flush=True)
    except Exception as error:
        report(root, identity, 'FAILED', reason=str(error))
        raise
