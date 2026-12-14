"""Rebuild figures/engineering_dec14.png from the four pinned local evidence files.

From v0.6, run `py -3.14 -B engineering/plot_dec14.py --output NEW.png`.
The reference rendering uses Matplotlib 3.11.2 and Microsoft YaHei. The three
CSV/JSON inputs are verification outputs. Only the utilization panel reads the
raw npu-smi captures, through summarize_devices and without extracting files.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile

from matplotlib import font_manager, rcParams
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from summarize_devices import load_monitor, monitor_window, stamp


HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / 'figures/engineering_dec14.png'
PAIRED = HERE / 'paired_step_verification.json'
METRICS = HERE / 'optimization_metrics_20261214.csv'
EXTRA = HERE / 'optimization_extra_20261214.csv'
ARCHIVE = HERE.parent / 'logs/acceleration_e.tar.gz'
PINS = {
    PAIRED: '83ab0a217cb0cba9080440f65f9e9852e73607208ca918b45d0a977313896a0c',
    METRICS: 'a57b54c8609b4f1c8bca22e99f9da2d8bd2e9372839a848a1760785af929501b',
    EXTRA: 'e50e69a734a959a191315b2b1c41f4042d85e44aa7befe234f821d082a89c880',
    ARCHIVE: 'a60b2877c0be8a81a4e16c034437b5ac38155a76ee89deb74e8310d7525164e7',
}
SEED = '2026121102'
DARK, MUTED, GRID = '#142e42', '#476175', '#d9e2e8'
BEFORE, AFTER, TRAIN, PEAK = '#73889a', '#04786e', '#235781', '#ad5314'


class MonitorMember:
    """Path-like input for the existing raw-column and timestamp checks."""
    def __init__(self, name, raw):
        self.name = name
        self.raw = raw

    def open(self, mode):
        if mode != 'rb':
            raise ValueError('Monitor data are read-only')
        return io.BytesIO(self.raw)

    def __str__(self):
        return self.name


def utilization(raw, run):
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as archive:
        monitors = []
        for i, arm in enumerate(('A', 'B')):
            name = f'utilization/node_{i}.jsonl'
            log = load_monitor(MonitorMember(name, archive.extractfile(name).read()))
            if log['host'] != run['nodes'][arm]['host'] or len(log['ids']) != 4:
                raise ValueError('Unexpected monitor host or card count')
            monitors.append(log)
    job = run['nodes']['A']['job']
    training = monitor_window(monitors, stamp(run['reconstructed_training_start_utc']),
                              stamp(run['training_finish_utc']), 30.)
    total = monitor_window(monitors, stamp(job['started_utc']), stamp(job['finished_utc']), 30.)
    for window in (training, total):
        if not math.isclose(window['ai_core_percent']['allocation_time_coverage'], 1):
            raise ValueError('Incomplete AI Core observations')
    return training, total


def evidence():
    raw = {path: path.read_bytes() for path in PINS}
    for path, pin in PINS.items():
        if hashlib.sha256(raw[path]).hexdigest() != pin:
            raise ValueError(f'Changed chart input {path.name}')
    report = json.loads(raw[PAIRED])
    base, notice, tri = (report['runs'][f'paired06-{key}-01'] for key in ('one', 'notice', 'tri'))
    metrics = csv.DictReader(io.StringIO(raw[METRICS].decode('utf8')))
    original, = (r for r in metrics if r['component'] == 'paired_step' and r['phase'] == 'training_s')
    if (not report['engineering_only'] or original['seed'] != SEED
            or float(original['candidate_s']) != base['cases'][SEED]['training_s']
            or original['q_sha256'] != base['cases'][SEED]['batch']['q_sha256']):
        raise ValueError('Inconsistent paired baseline')
    for comparison in report['comparisons'].values():
        for arm in comparison['arms'].values():
            if not all((comparison['behavior_exact'], arm['master_exact'], arm['bf16_exact'], arm['sgd_scalars_exact'])):
                raise ValueError('Changed shared seed or SGD state')
    rows = csv.DictReader(io.StringIO(raw[EXTRA].decode('utf8')))
    restored = {(r['model'], r['phase']): r for r in rows
                if r['component'] == 'full_diagnostic' and r['state'] == 'restored'}
    diagnostics = []
    lengths = []
    for size in ('0.6B', '1.7B'):
        for phase, label in (('measurement', '诊断总计'), ('distributions', '其中分布计算')):
            row = restored['Qwen3-'+size, phase]
            before, after = float(row['baseline_s']), float(row['candidate_s'])
            if row['exact'] != 'true' or not math.isclose(float(row['speedup']), before/after):
                raise ValueError('Unverified diagnostic comparison')
            diagnostics.append((f'{size}  {label}', before, after))
            if phase == 'measurement':
                lengths.append(f"{size}  {row['lengths'].replace(',', ' + ')}")
    clocks = [('单步训练', *(r['cases'][SEED]['training_s'] for r in (base, notice))),
              ('任务全程', *(r['nodes']['A']['job']['duration_s'] for r in (base, notice)))]
    return clocks, diagnostics, lengths, tri, *utilization(raw[ARCHIVE], tri)


def axes(fig, rect, limit, ticks):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, limit)
    ax.set_xticks(ticks)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color=GRID, linewidth=.8)
    ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=10)
    for side in ax.spines.values():
        side.set_visible(False)
    return ax


def heading(fig, x, y, title, detail):
    fig.text(x, y, title, fontsize=16, color=DARK, weight='bold')
    fig.text(x, y-.034, detail, fontsize=11, color=MUTED)


def paired_bars(ax, rows):
    ax.set_ylim(len(rows)-.48, -.52)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=11, color=DARK)
    for i, (_, before, after) in enumerate(rows):
        for value, y, color in ((before, i-.16, BEFORE), (after, i+.16, AFTER)):
            ax.barh(y, value, height=.26, color=color)
            ax.annotate(f'{value:,.1f}', (value, y), xytext=(5, 0), textcoords='offset points',
                        va='center', color=DARK, fontsize=10.5)
        ax.text(1.02, i, f'{before/after:.2f}×', transform=ax.get_yaxis_transform(),
                fontsize=12, va='center', weight='bold', color=AFTER)


def timeline(ax, tri):
    job = tri['nodes']['A']['job']
    case_ids = sorted(tri['cases'])
    ax.set_yticks(range(4), ['任务全程', *case_ids], fontsize=11, color=DARK)
    ax.set_ylim(3.5, -.5)
    for i, seed in enumerate([None, *case_ids]):
        if seed is None:
            left, width, color = 0, job['duration_s'], MUTED
        else:
            case = tri['cases'][seed]
            width = case['training_s']
            left = stamp(case['update_finished_utc']) - stamp(job['started_utc']) - width
            color = TRAIN
        ax.barh(i, width, left=left, color=color, height=.65)
        ax.text(left+width/2, i, f'{width:,.1f}', color='white', fontsize=11, weight='bold',
                va='center', ha='center')


def cores(ax, training):
    labels = []
    for n, node in enumerate(training['nodes']):
        for card, device in node['physical_devices'].items():
            stats = device['ai_core_percent']
            y = len(labels)
            mean, peak = stats['time_weighted_mean'], stats['sampled_peak']
            ax.barh(y, mean, height=.57, color=TRAIN)
            ax.text(mean+1.2, y, f'{mean:.1f}', va='center', color=DARK, fontsize=10.5, weight='bold')
            ax.scatter(peak, y, color=PEAK, marker='D', s=21)
            ax.text(peak+2, y, f'{peak}', va='center', color=PEAK, fontsize=10)
            labels.append(f'主机 {n}   卡 {card}')
    ax.set_ylim(7.5, -.5)
    ax.axhline(3.5, color=GRID, lw=1.2)
    ax.set_yticks(range(8), labels, fontsize=10.5, color=DARK)


def draw():
    clocks, diagnostics, lengths, tri, training, total = evidence()
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    family = next(font for font in ('Microsoft YaHei', 'Noto Sans CJK SC', 'Source Han Sans SC') if font in fonts)
    rcParams['font.family'] = family
    fig = Figure(figsize=(16, 10.5), dpi=150, facecolor='white')
    FigureCanvasAgg(fig)
    _, original, improved = clocks[0]
    mean = training['ai_core_percent']['time_weighted_mean']
    full_mean = total['ai_core_percent']['time_weighted_mean']
    fig.text(.035, .952, f'Qwen3-0.6B 双机单步用时减少 {1-improved/original:.1%}，三种子并发训练期间八卡 AI Core 均值为 {mean:.1f}%',
             fontsize=21, weight='bold', color=DARK)
    fig.text(.035, .908, 'EXP-002 v0.6   /   2026-12-14   /   author_smoke 单题工程实测   /   两台主机各 4 张 Ascend 910B2',
             fontsize=11.5, color=MUTED)
    for x, color, label in ((.737, BEFORE, '优化前'), (.822, AFTER, '优化后')):
        fig.text(x, .906, '■', color=color, fontsize=14)
        fig.text(x+.016, .908, label, color=DARK, fontsize=11)
    fig.text(.91, .908, '倍数 = 前 / 后', color=MUTED, fontsize=10.5)
    heading(fig, .035, .844, '双机 A/B 配对更新耗时（秒）', '同一种子 2026121102，64 条回答。优化前后逐臂核对，q 和 FP32、BF16 参数摘要一致。')
    paired_bars(axes(fig, [.115, .601, .319, .176], 1900, range(0, 1801, 450)), clocks)
    heading(fig, .54, .844, '三种子并发时间线（秒）',
            f"训练总跨度 {training['window_s']:.1f} 秒，三个训练步同时运行 {tri['reconstructed_all_training_overlap_s']:.1f} 秒。")
    timeline(axes(fig, [.62, .601, .344, .176], 1100, range(0, 1101, 200)), tri)
    fig.text(.035, .527, '单步含采样、反向和 SGD。任务全程取主机 0 的作业时钟，含启动、保存、恢复、重放和退出。', fontsize=10.5, color=MUTED)
    start = datetime.fromisoformat(tri['nodes']['A']['job']['started_beijing']).strftime('%H:%M:%S')
    fig.text(.62, .527, f'时间线从北京时间 {start} 起算，按更新日志重建。', fontsize=10.5, color=MUTED)
    heading(fig, .035, .454, '恢复检查点后的全参数诊断耗时（秒）',
            '每个模型固定一对轨迹，Token 数分别为  ' + '    /    '.join(lengths) + '。')
    paired_bars(axes(fig, [.151, .135, .283, .247], 390, range(0, 381, 90)), diagnostics)
    heading(fig, .54, .454, '三种子训练窗口内各物理卡的 AI Core 利用率（%）',
            f'蓝条为时间加权均值，菱形为采样峰值。按任务全程计算，八卡均值为 {full_mean:.1f}%。')
    cores(axes(fig, [.62, .135, .344, .247], 100, range(0, 101, 20)), training)
    samples = [node['samples_in_window'] for node in training['nodes']]
    fig.text(.035, .063, '每项计时来自一次实测。分布计算已计入诊断总时长，跨模型的轨迹长度不同。', fontsize=10.5, color=MUTED)
    fig.text(.54, .063, f'约每 30 秒采样，两机分别采得 {samples[0]}、{samples[1]} 个点，覆盖率 100%。整卡读数包含其他进程。', fontsize=10.5, color=MUTED)
    fig.text(.035, .022, '来源   paired_step_verification.json    /    optimization_metrics_20261214.csv    /    optimization_extra_20261214.csv    /    acceleration_e.tar.gz · utilization',
             fontsize=9.5, color=MUTED)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT, help='New PNG destination')
    args = parser.parse_args()
    image = io.BytesIO()
    draw().savefig(image, format='png', dpi=150)
    with args.output.open('xb') as stream:
        stream.write(image.getvalue())
    print(args.output, hashlib.sha256(image.getvalue()).hexdigest())


if __name__ == '__main__':
    main()
