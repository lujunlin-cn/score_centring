"""Plot verified single-host author_smoke measurements with Pillow and Microsoft YaHei.

    py -3.11 -B engineering/plot_single_host.py logs/single_host_20261214.tar.gz \
        --paired logs/acceleration_e.tar.gz --output figures/single_host_20261214.png

Each bar uses its own seed's control. Training spans cover the union of concurrent
seed intervals, and allocated card-hours use those spans, not device utilization.
"""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import tarfile

from PIL import Image, ImageDraw, ImageFont

import single_host_usage
import verify_single_host


ROOT = Path(__file__).resolve().parents[1]
SEEDS = verify_single_host.SEEDS
DARK, MUTED, GRID = '#142e42', '#476175', '#d9e2e8'
BEFORE, AFTER, TRAIN, PEAK = '#73889a', '#04786e', '#235781', '#ad5314'


def saved(base, candidate):
    return (1 - candidate/base)*100


def observations(path, paired, pin=None):
    audit = verify_single_host.verify(path, pin, paired)
    cases = audit['verified_cases']
    times = {(r['case'], r['metric']): r for r in audit['comparisons'] if r['status'] == 'PASS'}
    values = [[None]*3 for _ in range(5)]
    with tarfile.open(path, 'r:gz') as archive:
        for i, seed in enumerate(SEEDS):
            key = f'verl01/case{i}'
            if key in cases and key+'/paired' not in audit['failures']:
                warm = cases[key]['warm_median_s']
                values[0][i] = saved(warm['current'], warm['verl'])
                values[1][i] = saved(warm['copy'], warm['verl'])
            key = f'diag17/{seed}'
            if key in cases:
                detail = json.load(archive.extractfile(key+'/summary.json'))
                trials = [times[key, f'evaluation_overlap_A_{j}'] for j in (0, 1)]
                serial = sum(row['baseline_s'] for row in trials)
                parallel = sum(row['candidate_s'] for row in trials)
                values[2][i] = saved(serial, parallel)
                # The two arms each pay their own evaluation warmup once.
                setup = (detail['learner_eval_warmup_s'], detail['replica_eval_warmup_s'],
                         detail['replica_load_s'], detail['replica_copy_and_check_s'])
                if not all(verify_single_host.positive(seconds) for seconds in setup):
                    raise ValueError(f'Invalid evaluation setup times for {seed}')
                serial += setup[0]
                parallel += sum(setup[1:])
                values[3][i] = saved(serial, parallel)
            cache = times.get((f'diag07/{seed}', 'cross_arm_cache_B_0'))
            if cache:
                values[4][i] = saved(cache['baseline_s'], cache['candidate_s'])
    usage = single_host_usage.report(path, audit['sha256'], paired)
    return audit, usage, values


def timing_tables(audit, usage):
    cases, stages = audit['verified_cases'], usage['stages']
    prefetch, steps = [], []
    matched = usage['matched_step_comparison']
    single = stages[matched['stage']]['main'] if matched else stages.get('tr01', {}).get('observed_main')
    dual = usage['dual_host_step']
    for seed in SEEDS:
        suffix = str(seed)[-4:]
        arms = [cases.get(f'{stage}/{seed}', {}) for stage in ('pre01', 'pre02')]
        exact = audit['prefetch_pairs'].get(str(seed), {}).get('status') == 'PASS'
        seconds = [arm.get('sampling_backward_s') for arm in arms]
        bad = any(f'{stage}/{seed}' in audit['failures'] for stage in ('pre01', 'pre02'))
        if all(arms):
            bad |= not exact or not all(arm.get('dual_host_receipts_verified') for arm in arms)
        prefetch.append((suffix, *seconds, bad))
        steps.append((suffix, dual['per_seed_s'][seed], single['per_seed_s'][seed] if single else None, False))
    windows = [stages.get(k, {}).get('main', {}) for k in ('pre01', 'pre02')]
    prefetch.append(('并发总历时', *(w.get('span_s') for w in windows), any(r[3] for r in prefetch)))
    for label, key in [('并发总历时', 'span_s'), ('分配卡时', 'allocated_card_h')]:
        steps.append((label, dual[key], single[key] if single else None, False))
    return prefetch, steps


@lru_cache(maxsize=None)
def font(size, bold):
    face = 'msyhbd.ttc' if bold else 'msyh.ttc'
    return ImageFont.truetype(str(Path('C:/Windows/Fonts')/face), size)


def render(audit, usage, values):
    image = Image.new('RGB', (1920, 1300), 'white')
    draw = ImageDraw.Draw(image)

    def text(x, y, label, size=25, color=DARK, bold=False, anchor='lm'):
        draw.text((x, y), label, fill=color, anchor=anchor, font=font(size, bold))

    def rule(y, start=64, end=1856):
        draw.line((start, y, end, y), fill=GRID, width=2)

    text(64, 62, '单机四卡训练与诊断优化', 48, bold=True)
    text(64, 128, 'EXP-002 v0.6    /    Qwen3    /    Ascend 910B2    /    author_smoke 隔离压力题    /    2026-12-14', 25, MUTED)
    status = audit['status']
    progress = f"{status}    {audit['verified_count']}/{audit['required_cases']} 个案例通过单项核验"
    text(1856, 68, progress, 28, AFTER if status == 'PASS' else PEAK, True, 'rm')
    rule(168)
    text(64, 211, '省时率', 31, bold=True)
    text(194, 212, '（基线耗时 − 候选耗时）／ 基线耗时', 22, MUTED)
    labels = [('0.6B   veRL 分块回传', '对照融合采样，取两次暖机后耗时中位数'),
              ('0.6B   veRL 分块回传', '对照原生异步 copy，两侧均用分块与图连接'),
              ('1.7B   评测与诊断并行', '对照串行，合计两次暖机后测试'),
              ('1.7B   评测与诊断并行，计入启动', '两侧各加一次预热，并行侧另加副本加载、复制与校验'),
              ('0.6B   B 臂复用初始策略缓存', '对照 B 臂独立重放，每个种子一次完整微批')]
    data = [v for row in values for v in row if v is not None]
    lo = 5*math.floor(min([-5, *data])/5)
    hi = 5*math.ceil(max([5, *data])/5)
    width = 262
    zero = round(-lo*width/(hi-lo))
    for j, seed in enumerate(SEEDS):
        x = 660 + j*411
        text(x+width/2, 211, f'种子 {seed}', 24, TRAIN, True, 'mm')
        for tick in (lo, 0, hi):
            at = x + round((tick-lo)*width/(hi-lo))
            draw.line((at, 278, at, 704), fill=BEFORE if tick == 0 else GRID, width=2)
            text(at, 256, f'{tick}%', 19, MUTED, anchor='mm')
        for i, row in enumerate(values):
            y = 318 + i*86
            if j == 0:
                title, context = labels[i]
                text(64, y-17, title, 26, bold=True)
                text(64, y+20, context, 21, MUTED)
            value = row[j]
            if value is None:
                text(x+width+113, y, '缺数据', 22, PEAK, anchor='rm')
                continue
            color = AFTER if value >= 0 else PEAK
            end = round((value-lo)*width/(hi-lo))
            if zero != end:
                draw.line((x+zero, y, x+end, y), fill=color, width=19)
            text(x+width+113, y, f'{value:+.2f}%', 24, color, True, 'rm')
    rule(724)
    prefetch, steps = timing_tables(audit, usage)

    def table(x, title, headers, rows):
        text(x, 779, title, 30, bold=True)
        for offset, name in zip((0, 370, 614, 852), headers):
            text(x+offset, 844, name, 23, MUTED, anchor='rm' if offset else 'lm')
        rule(872, x, x+852)
        for i, (label, base, candidate, failed) in enumerate(rows):
            y = 906 + i*50
            total = i >= 3
            if i == 3:
                rule(y-26, x, x+852)
            text(x, y, label, 25, DARK, total)
            fmt = '.3f' if label == '分配卡时' else '.2f'
            for offset, number in ((370, base), (614, candidate)):
                value = format(number, fmt) if number is not None else '—'
                text(x+offset, y, value, 25, DARK, total, 'rm')
            if failed:
                text(x+852, y, '复核失败', 23, PEAK, True, 'rm')
            elif base is None or candidate is None:
                text(x+852, y, '—', 25, MUTED, anchor='rm')
            else:
                rate = saved(base, candidate)
                text(x+852, y, f'{rate:+.2f}%', 25, AFTER if rate >= 0 else PEAK, True, 'rm')

    table(64, '0.6B   相同三组采样与反向', ('种子尾号', '预取 1 组（秒）', '预取 2 组（秒）', '省时率'), prefetch)
    table(1004, '0.6B   每种子八组，含一次双臂 SGD（秒）', ('种子尾号', '双机 8 卡', '单机 4 卡', '观测差额'), steps)
    text(64, 1106, '逐组核对 Token 和 q，三组结束后比对双臂梯度。', 22, MUTED)
    rule(1144)
    exact = usage['matched_step_comparison'] is not None
    history = any('tr01' in k for k in audit['failed_attempts'])
    failed = any(key.startswith('tr01') for key in audit['failures'])
    if exact:
        step_note = '三种子整步已配对。卡时按总历时乘卡数计算。'
        if history:
            step_note += '历史失败尝试单独归档。'
    elif failed or history:
        step_note = '八组表为已提交 SGD 的观测耗时。跨运行 FP32 权重逐位对照失败，计时仅用于资源核算。'
    else:
        step_note = '整步配对待验证。'
    text(64, 1181, step_note, 23, DARK if exact else PEAK, True)
    text(64, 1221, '并发总历时从最早开始计到最晚结束。正值表示省时或节约卡时，负值表示开销增加。横线表示待核验。', 21, MUTED)
    text(64, 1262, f"归档 SHA-256 前 16 位    单机 {audit['sha256'][:16]}    ·    双机 {audit['paired_sha256'][:16]}", 19, MUTED)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, nargs='?', default=ROOT/'logs/single_host_20261214.tar.gz')
    parser.add_argument('--paired', type=Path, default=single_host_usage.PAIRED)
    parser.add_argument('--sha256', help='Expected SHA-256 of the single-host archive')
    parser.add_argument('--output', type=Path, required=True, help='Create a new PNG file')
    args = parser.parse_args()
    audit, usage, values = observations(args.archive, args.paired, args.sha256)
    image = render(audit, usage, values)
    with args.output.open('xb') as stream:
        image.save(stream, format='PNG', dpi=(160, 160))
    print(json.dumps(dict(output=str(args.output), status=audit['status'], cases=audit['verified_count'],
                          matched_step=usage['matched_step_comparison'] is not None, sha256=audit['sha256'])))


if __name__ == '__main__':
    main()
