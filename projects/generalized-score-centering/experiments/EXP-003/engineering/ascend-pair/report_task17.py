"""Generate deterministic TASK-039 engineering tables from the two checked six-card summaries.

    py -3.11 -B report_task17.py --evidence runs/20261216
"""
import argparse
import csv
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile

from check_task17 import HERE, TEMPLATE, check, positive, require, sha


def load_pair(root, plan):
    receipt = check(root, plan)
    require(receipt['engineering_summaries'] == 'verified', 'Both result.json files are required')
    reports = []
    for stage in ('six17', 'gram_six17'):
        item = receipt['stages'][stage]
        raw = (root / item['label'] / 'result.json').read_bytes()
        require(sha(raw) == item['summary'], 'Engineering evidence changed during verification')
        reports.append(json.loads(raw))
    training, diagnostic = reports
    for row in training['pairs']:
        stats = row['stats']
        require(stats['mixed_groups'] <= stats['correct'] <= 64 - stats['mixed_groups'],
                'Inconsistent correct response count')
        for key in ('load_s', 'replay_s'):
            require(positive(row['restore'][key]), 'Invalid restore time')
        for branch in row['updates'].values():
            require(positive(branch['seconds']), 'Invalid update time')
    return receipt, training, diagnostic


def metrics(receipt, training, diagnostic):
    text = StringIO(newline='')
    writer = csv.writer(text, lineterminator='\n')
    writer.writerow(('source', 'seed', 'logical_pair', 'branch', 'metric', 'value', 'unit'))
    update = receipt['stages']['six17']['label'] + '/result.json'
    gram = receipt['stages']['gram_six17']['label'] + '/result.json'
    writer.writerow((update, '', '', '', 'update_wall', training['update_wall_s'], 's'))
    writer.writerow((update, '', '', '', 'restore_wall', training['restore_wall_s'], 's'))
    writer.writerow((update, '', '', '', 'total_valid_tokens_per_s', training['total_valid_tokens_per_s'], 'token/s'))
    writer.writerow((gram, '', '', '', 'gram_wall', diagnostic['gram_wall_s'], 's'))
    for step, probe in zip(training['pairs'], diagnostic['pairs'], strict=True):
        seed, pair = step['seed'], step['pair']
        stats, restored = step['stats'], step['restore']
        for metric, value, unit in (
            ('valid_tokens', stats['valid_tokens'], 'token'),
            ('correct', stats['correct'], 'response'),
            ('mixed_groups', stats['mixed_groups'], 'group'),
            ('paired_step', step['seconds'], 's'),
            ('valid_tokens_per_s', step['valid_tokens_per_s'], 'token/s'),
            ('restore_load', restored['load_s'], 's'),
            ('restore_replay', restored['replay_s'], 's'),
            ('restored_arms', restored['arms'], 'arm'),
            ('replayed_groups', restored['groups'], 'group'),
        ):
            writer.writerow((update, seed, pair, '', metric, value, unit))
        for arm in ('A', 'B'):
            branch = step['updates'][arm]
            for metric, value, unit in (
                ('gradient_norm', branch['update']['norm'], 'L2'),
                ('parameter_change', branch['update']['delta_l2'], 'L2'),
                ('update_and_check', branch['seconds'], 's'),
                ('learner_peak_allocated', step['peak_learner_bytes'][arm], 'byte'),
            ):
                writer.writerow((update, seed, pair, arm, metric, value, unit))
        writer.writerow((gram, seed, pair, '', 'valid_tokens', probe['valid_tokens'], 'token'))
        writer.writerow((gram, seed, pair, '', 'max_probability_error', probe['max_abs'], 'absolute'))
        writer.writerow((gram, seed, pair, '', 'reference_over_optimized', probe['ratio'], 'ratio'))
        for i, label in enumerate(('reference', 'optimized')):
            writer.writerow((gram, seed, pair, label, 'compute', probe['seconds'][i], 's'))
            writer.writerow((gram, seed, pair, label, 'peak_allocated', probe['peak_bytes'][i], 'byte'))
    return text.getvalue()


def markdown(receipt, training, diagnostic):
    pairs = training['pairs']
    tokens = sum(row['stats']['valid_tokens'] for row in pairs)
    lines = [
        '# TASK-039 · Qwen3-1.7B 单机六卡工程验收', '',
        '**工程范围 COMPLETE。正式训练方案与派发均待研究者批准。**', '',
        '三对 910B2 分别使用一个种子。每对在同一道 author_smoke 工程题上生成 8 组独立随机流，'
        '每组 8 条回答。A 为普通分数，B 为全词表中心化分数，两臂共享轨迹和奖励，各完成一次全参数 SGD 更新。',
        '', '## 并发更新', '',
        f"三个种子合计 {tokens:,} 个有效回答 token。更新阶段墙钟 {training['update_wall_s']:.2f} 秒，"
        f"六卡合计 {training['total_valid_tokens_per_s']:.2f} token/s。每条轨迹计一次。"
        '墙钟含启动与退出，单步时间从预热后开始并包含断点写入。', '',
        '| 种子 | 逻辑卡对 | 正确 / 64 | 混合组 / 8 | 有效 token | 单步秒 | token/s |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for row in pairs:
        stats = row['stats']
        lines.append(f"| {row['seed']} | {row['pair']} | {stats['correct']} | {stats['mixed_groups']} | "
                     f"{stats['valid_tokens']} | {row['seconds']:.2f} | {row['valid_tokens_per_s']:.2f} |")
    lines += ['', '| 种子 | 臂 | 裁剪前梯度 L2 | FP32 主权重变化 L2 | 更新与核验秒 | 学习进程峰值 GiB |',
              '|---|---|---:|---:|---:|---:|']
    for row in pairs:
        for arm in ('A', 'B'):
            branch = row['updates'][arm]
            step = branch['update']
            lines.append(f"| {row['seed']} | {arm} | {step['norm']:.8g} | {step['delta_l2']:.8g} | "
                         f"{branch['seconds']:.2f} | {row['peak_learner_bytes'][arm] / 2**30:.2f} |")
    lines += ['', '峰值取 PyTorch NPU 进程分配量，学习臂按每组反向后的记录取最大值。采样进程的独立分配另计。',
              '', '## 新进程恢复', '',
              f"恢复阶段墙钟 {training['restore_wall_s']:.2f} 秒。恢复入口检查两臂 FP32 主权重、BF16 投影、"
              '优化器和随机流，重新生成上一步的轨迹并核对概率与奖励。重放计时包含采样器加载。',
              '', '| 种子 | 恢复臂数 | 重放组数 | 加载与校验秒 | 重放秒 |',
              '|---|---:|---:|---:|---:|']
    for row in pairs:
        restore = row['restore']
        lines.append(f"| {row['seed']} | {restore['arms']} | {restore['groups']} | "
                     f"{restore['load_s']:.2f} | {restore['replay_s']:.2f} |")
    mode = '详细模式含普通分数、中心化分数和交叉内积' if diagnostic['detailed'] else '普通模式覆盖 8×8 中心化分数矩阵'
    lines += ['', '## 全参数 Gram 诊断', '',
              f"诊断阶段墙钟 {diagnostic['gram_wall_s']:.2f} 秒。{mode}。每个种子在更新后的 A 臂权重上"
              '用一组工程轨迹对照参考与优化实现。两者通过摘要一致性和直接 VJP 核验。'
              '倍率为诊断计算时间之比，峰值列按参考、优化顺序排列。', '',
              '| 种子 | 有效 token | 最大概率误差 | 参考秒 | 优化秒 | 倍率 | 峰值 GiB |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for row in diagnostic['pairs']:
        before, after = row['seconds']
        peaks = ' / '.join(f'{value / 2**30:.2f}' for value in row['peak_bytes'])
        lines.append(f"| {row['seed']} | {row['valid_tokens']} | {row['max_abs']:.6g} | "
                     f"{before:.2f} | {after:.2f} | {row['ratio']:.3f}× | {peaks} |")
    restart = receipt['stages']['restart_six17']
    lines += ['', '## 恢复后继续更新', '',
              f"三种子连续两步与另起进程从首步断点恢复后推进第二步的对照通过。第二步共 {restart['verified_tokens']:,} 个有效回答 token。"
              '使用新随机键逐组核对轨迹、概率、随机流、奖励、优势、归一化分母及两臂梯度、FP32 主权重、BF16 投影和优化器。'
              '逐种子摘要见 [本地复核](check_restart17.json)。',
              '', '## 适用范围与复核', '',
              '结论限于工程题的双臂更新、重放、恢复后继续一步及普通模式 Gram。正式方案需确定研究问题、对照、独立题表、'
              '步数、种子、预算和统计规则。正式长跑需绑定获批方案，完成独立审查和执行冻结。',
              '', '本地检查器核对三份汇总及随附的源码清单。恢复和 Gram 对照依据真机收据。'
              '逐项原始数值见 [metrics.csv](metrics.csv)。', '']
    for stage in receipt['stages'].values():
        label = stage['label']
        manifest = '清单待归档' if stage['manifest'] == 'missing' else f'[清单]({label}/run_manifest.json) 已核对'
        lines.append(f"- [{label}]({label}/result.json) 汇总 SHA-256 `{stage['summary']}`，{manifest}。")
    return '\n'.join(lines) + '\n'


def generate(root):
    data = load_pair(root, json.loads(TEMPLATE.read_bytes()))
    outputs = {'metrics.csv': metrics(*data).encode(), 'report.md': markdown(*data).encode()}
    for name, content in outputs.items():
        target = root / name
        if target.exists() and target.read_bytes() != content:
            raise FileExistsError(f'Existing report differs at {target}')
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for name, content in outputs.items():
            staged = Path(tmp) / name
            staged.write_bytes(content)
            try:
                os.link(staged, root / name)
            except FileExistsError:
                if (root / name).read_bytes() != content:
                    raise
    return {name: sha(content) for name, content in outputs.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=HERE/'runs/20261216')
    args = parser.parse_args()
    try:
        print(json.dumps(generate(args.evidence), indent=2))
    except (OSError, KeyError, ValueError, TypeError, tarfile.TarError) as error:
        sys.exit(f'Report generation failed: {error}')
