"""Render the evidence cut to Markdown. The frozen statistics remain read-only."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

VERSION = Path(__file__).resolve().parents[1]
DEFAULT_RUN = VERSION / "runs/RUN-001"
CN = timezone(timedelta(hours=8))
CONTRASTS = ("G_vs_MC", "C24_vs_MC24", "C32_vs_MC32", "J_vs_MC", "P_vs_MC",
             "Ptail_vs_MC", "MC24_vs_MC", "MC32_vs_MC", "TOP32_vs_MC")
METHODS = ("L0", "MC", "P", "G", "J", "C24", "MC24", "C32", "MC32", "Ptail", "TOP32")


def read(path):
    return json.loads(path.read_bytes())


def pct(x, n=2, signed=False):
    if x is None:
        return "待定"
    value = f"{x:+.{n}%}" if signed else f"{x:.{n}%}"
    return value.replace("-", "−")


def change(gain, n=2):
    if gain is None:
        return "待定"
    if gain == 0:
        return "持平"
    return ("降低 " if gain > 0 else "增加 ") + pct(abs(gain), n)


def interval(values):
    if not values:
        return "待齐"
    return " 至 ".join(pct(x, 2, True) for x in values)


def stamp(utc):
    return datetime.fromisoformat(utc).astimezone(CN).strftime("%Y-%m-%d %H:%M:%S")


def estimate(x):
    return f"{x:,.2f}".replace("-", "−")


def table(header, rows, left=1):
    def line(cells):
        return "| " + " | ".join(str(x) for x in cells) + " |"
    return "\n".join([line(header), line(["---"]*left + ["---:"]*(len(header)-left)),
                      *(line(r) for r in rows)])


def render(run):
    summary, manifest, diagnostics, audit, numerical = [
        read(run/(name+".json")) for name in
        ("summary", "run_manifest", "diagnostics", "receipt_audit", "numerical")]
    if not (summary["groups"] == audit["groups"] == numerical["groups"] == sum(manifest["closed_rows"])
            and manifest["ordered_rows_sha256"] == audit["rows_sha256"] == numerical["rows_sha256"]):
        raise ValueError("Source cuts disagree")
    conf, cal = (summary["comparisons"][phase] for phase in ("confirm", "cal"))
    c, a = (diagnostics[phase] for phase in ("confirm", "cal"))
    end = conf["G_vs_MC"]
    complete = summary["status"] == "COMPLETE"
    gains = {name: rec["gain"] for name, rec in conf.items()}
    methods = audit["phases"]["confirm"]["methods"]
    status = summary["primary"]
    controls = c["g_energy"]
    geometry = read(VERSION/"verification/calibration_geometry.json")
    oracle = geometry["control"]["mse"]
    sensitivity = numerical["observed"]["confirm"]
    zero = sensitivity["overall"]["to_zero"]
    gate = manifest["environment"]["smoke_evidence"]["linearity"]
    main = f"公开时钟 G 相对普通赢家 MC 的整组均方误差{change(gains['G_vs_MC'])}"
    cost = (f"同字节预算下，C24 相对 MC24 {change(gains['C24_vs_MC24'])}，"
            f"C32 相对 MC32 {change(gains['C32_vs_MC32'])}。")
    precis = (f"确认集有 {c['groups']}/96 题，其中 {c['mixed']} 题奖励有差异。"
              f"{main}。{cost}")
    phase_title = "确认集" if complete else "确认集已封存部分"
    blocks = ["# Qwen3-0.6B 固定快照的 Score Centering 更新恢复",
              f"EXP-002 v1.2 · RUN-001 · 截至北京时间 {stamp(manifest['cut_utc'])} · **{summary['status']}**",
              f"**{phase_title}**　{precis}",
              (f"统计判定 **{status['statistical_decision']}**，含数值审查的主判定 **{status['decision']}**。"
               f"三份 A32 快照只读，参数更新次数为 0。结论限于这份采样日志上的裁剪前全参数恢复误差。")]
    if complete:
        blocks += [(f"主终点的 95% 配对区间为 {interval(end['ci95'])}，"
                    f"有效重抽 {end['valid_resamples']:,}/5,000 次。"
                    f"删一种子的降幅分别为 {'、'.join(pct(x, 2, True) for x in end['leave_one_seed'])}，"
                    f"删一题范围为 {interval(end['leave_one_group_range'])}。")]
    else:
        blocks += [(f"仍缺 {96-c['groups']} 道确认题。已提交前缀只作描述。"
                    "按冻结协议，完整确认集到齐后计算重抽区间与删一敏感性。"
                    "混合题耗时较长，时间截尾的前缀可能低估其占比。")]
    blocks += ["[决策简报 PDF](report.pdf) · [冻结协议](../../protocol_freeze.md) · "
               "[实现审查](../../implementation_audit.md) · [执行冻结](execution_freeze.json) · "
               "[证据包索引](evidence/index.json)",
               "![校准与确认集对照](figures/calibration_gains.png)",
               "## 样本、奖励和全参数测量",
               (f"初始后训练 Qwen3-0.6B 采样，三个历史训练种子各取第 32 步 A 臂作为学习器。"
                f"每题 8 个回答，已收 {audit['groups']}/120 题、{audit['responses']}/960 个回答、"
                f"{audit['tokens']:,} 个有效位置。作者 Countdown 零基索引 416–439 用于校准，"
                "448–543 用于确认，440–447 保留。固定 D 提示、关闭内置 thinking、温度 1、"
                "全词表、首个 EOS 计入，长度上限 1,024。"),
               table(["阶段", "种子", "题数", "混合题", "正确回答", "有效位置", "G 对 MC 降幅"],
                     [("校准" if r["phase"] == "cal" else "确认", r["seed"],
                       f"{r['observed']}/{r['planned']}", r["mixed"], f"{r['correct']}/{r['responses']}",
                       f"{r['valid_tokens']:,}", pct(summary["comparisons"][r["phase"]]["G_vs_MC"]
                                                   ["seed_gains"][summary["seed_order"].index(r["seed"])], 2, True))
                      for r in summary["coverage"]]),
               table(["阶段", "格式错误", "表达式错误", "数字使用错误", "数学错误", "正确", "长度截断"],
                     [[label, *[r["reasons"].get(k, 0) for k in ("format", "expression", "numbers", "math", "correct")],
                       r["truncated"]] for label, r in (("校准", a), ("确认", c))]),
               ("最后一对完整答案标签内的表达式用 AST 和有理数校验。截断单独统计，可与前五类重合。"
                "系数为 (奖励 − 组均值)/7。恒奖题保留回答、载荷和严格零 Gram。混合题按 4 个宽度 2 的微批"
                "先在两卡间聚合全部 596,049,920 个参数，再对 18 个整组向量作 FP64 内积。"
                "L0 使用实际 FP32 行在 FP64 下重归一后的行为律。两复本同一编号的不同方法共享第一个行为赢家。"),
               "## 冻结对照与估计",
               ("以 L0 为参考，MSE 取两份误差向量平方范数的均值，偏差平方估计取两份误差内积，"
                "方差估计取半差平方范数。有限样本的内积可为负。每个种子先做等题平均，三个种子等权再取比。"
                "降幅为 1 − 候选 MSE / 基线 MSE。正值表示误差下降。"),
               table(["候选对基线", "校准降幅", "确认降幅", "跨种子 SD", "95% 区间", "确认胜出混合题"],
                     [(key.replace("_vs_", " 对 "), pct(cal[key]["gain"], 3, True), pct(gains[key], 3, True),
                       pct(conf[key]["seed_sd"], 3), interval(conf[key]["ci95"]),
                       f"{c['wins'][key]}/{c['mixed']}") for key in CONTRASTS]),
               ("确认集的每题均方误差、偏差平方估计、方差估计和相对 L0 能量按下表汇总。"
                "最后一列是两个阶段合计的单复本字节数。L0 按稠密行折算。"),
               table(["接口", "MSE", "偏差平方估计", "方差估计", "MSE / L0 能量", "每复本字节"],
                     [(m, estimate(methods[m]["mse"]), estimate(methods[m]["bias2"]),
                       estimate(methods[m]["variance"]),
                       pct(methods[m]["mse"]/audit["phases"]["confirm"]["reference_norm2"], 4),
                       f"{summary['payload_totals'][m]:,}") for m in METHODS]),
               ("P 额外记录赢家的准确概率，在协议限定的单次统一无偏、最坏风险有限条件下与 MC 共用梯度。"
                "Ptail 显式保留该概率并按学习器分配尾部。G 采用单位系数和同一套公开时钟。J 增加赢家概率，"
                "J 与 C24、C32 的固定系数均为 0.7378079135542791。MC24、MC32 将逐题预算按 18 位编号打包，"
                "余量用于部分位置的第二次独立抽样。TOP32 是确定性比例尾，主动作在头部以外时也按原规则处理。"),
               (f"相对单次 MC，J 的 MSE {change(gains['J_vs_MC'])}，每位置 12 字节。"
                f"Ptail 的 MSE {change(gains['Ptail_vs_MC'])}，其偏差平方估计占 MSE 的 "
                f"{pct(methods['Ptail']['bias2']/methods['Ptail']['mse'])}。"
                f"TOP32 相对 MC {change(gains['TOP32_vs_MC'], 4)}，每位置 384 字节，是单次 MC 的 96 倍。"
                f"确认集行为概率前 32 项平均覆盖 {pct(c['mean_q_head32'], 4)}。"),
               "![各接口单复本字节成本](figures/payload_cost.png)",
               "## 为什么公开时钟会增加误差",
               ("令 M 为 MC 误差，H 为 MC 误差减去 G 误差。G 相对 MC 的误差增量为 "
                "(平均 ‖H‖² − 2 平均〈M,H〉) / 平均 ‖M‖²。"
                "前一项是增加的控制项能量，后一项是交叉抵消量。"),
               table(["阶段", "控制项能量", "交叉抵消", "净增量", "赢家一致率", "平均 TV", "学习器最大概率均值"],
                     [(label, pct(r["g_energy"]["control_fraction"]), pct(r["g_energy"]["cancellation_fraction"]),
                       pct(r["g_energy"]["control_fraction"]-r["g_energy"]["cancellation_fraction"], 2, True),
                       pct(r["matching_winners"]/(2*r["tokens"])), f"{r['mean_tv']:.5f}", f"{r['mean_p_max']:.5f}")
                      for label, r in (("校准", a), ("确认", c))]),
               (f"确认集增加的能量为 {pct(controls['control_fraction'])}，交叉项抵消 {pct(controls['cancellation_fraction'])}。"
                "赢家相同的频率只描述动作编号，完整梯度对误差的权重还取决于前缀、奖励系数和学习器 Jacobian。"
                f"校准集事后最优共同倍率为 {oracle['optimal_coefficient']:.5f}，"
                f"按另两个校准种子的方差选倍率，留出种子合并降幅为 {pct(geometry['held_gain'])}。"
                "该计算只分析已存方向。确认主终点使用单位系数。"
                "[校准计算](../../verification/calibration_geometry.md) · [独立交叉复核](../../verification/geometry_review.md)"),
               "## 理论判断与研究决策",
               ("路线一适合保留为带有明确接口限制的理论候选。均匀参考分布、单次连续时钟竞争、分数有界且逐表无偏时，"
                "有限词表证书给出十组严格分离。此处的学习器分布高度集中，同预算 MC 还能对部分位置多抽一个编号。"
                "这些条件改变了可比较的风险。"
                "[有限证书](../../finite_gap.md) · [复算数据](../../verification/theory_checks.json)"),
               ("另一个两环境构造固定学习器分布和分数表，改变行为概率，保持三组去编号的两两多重集相同。"
                "对观察辅助随机性前选两个实系数的指定线性族，最坏遗憾除以 MC 风险可趋于 1/4。"
                "构造依赖重复概率和分数值，绝对风险趋零。该结论限于指定观测及线性族。"
                "[推导](../../verification/calibration_geometry.md) · [审查边界](../../verification/geometry_review.md)"),
               ("当前证据支持研究接口限制和估计误差的关系。若后续批准跨模型验证，建议预先明确"
                "哪些分布条件可观察、系数如何在独立样本锁定、同字节多编号对照如何计费。"
                "1.7B 验证和 0.6B 新训练由研究者另行决定。模型训练收益及等墙钟提速仍待直接测量。"),
               "## 统计与数值边界",
               ("确认集按种子分层、题级配对重抽 5,000 次，使用 PCG64(20261216)。"
                "预期实用量级要求 95% 下端高于 5%、至少两个种子为正、删任一种子仍为正。"
                "上端低于 0 对应反向。门槛还包括每种子至少 8 个混合题、至少 4,750 个有效重抽和数值稳定。"
                "其余对照均为次要分析，区间逐项报告。"),
               (f"固定当前题目，主点估计触及零需要至少约 {pct(zero['relative_vector'], 4)} 的统一相对向量扰动，"
                f"或 {pct(zero['relative_energy'], 4)} 的相对能量扰动。"
                f"已存确认 Gram 到点估计与分种子统计的最大算术差为 {sensitivity['arithmetic']['max_absolute_error']:.3g}。"
                "这些半径是最不利扰动模型下的触线距离。单题工程重放给出的归一化差异"
                f"为 {gate['contrast_mc_relative']:.7f}，低于 0.005 预警值。"
                "工程题原始奖励全零，反传检查用了显式模拟系数，未计入实验。全体 BF16 反向误差上界仍未知。"
                "[数值复核](numerical.json) · [方法](../../verification/numerical_review.md)"),
               "## 设备与实际工作量",
               ("单机 6 张 Ascend 910B2，三对设备各运行一个种子。复用图采样、veRL 激活卸载、"
                "七投影反向、有序 KV Triton、八段反传和 FP32 累积。每题记录各方向耗时与载荷。"
                "并行微批、CPU 处理与各方法共享计算存在重叠。"),
               table(["阶段", "整组反向方向", "恒奖题平均秒", "混合题平均秒", "每卡分配峰值 GiB", "单进程 RSS 峰值 GiB"],
                     [(label, r["gradient_directions"], f"{r['elapsed_by_group']['constant']['mean_s']:.1f}",
                       f"{r['elapsed_by_group']['mixed']['mean_s']:.1f}",
                       f"{r['peak_torch_allocated_bytes_per_device']/2**30:.2f}",
                       f"{r['peak_rss_kib_per_worker']/2**20:.2f}") for label, r in (("校准", a), ("确认", c))]),
               ("显存列为 PyTorch 分配器的观测峰值。每个反向方向包含四个微批。整组时长不跨种子相加作为墙钟。"
                "L0 每位置 607,744 字节为等效成本，存档记录行摘要及参数 Gram。"
                "实际占用和分项时间见[逐题记录](costs.csv)与[分项统计](diagnostics.json)。"),
               "![校准每题实际耗时](figures/calibration_runtime.png)",
               "## 如何复核",
               (f"已由独立程序复算 {audit['analysis_checks']['risk_entries']:,} 行风险表、"
                f"{audit['analysis_checks']['cost_rows']} 行费用表、"
                f"{audit['analysis_checks']['bootstrap_rows']:,} 行重抽和 {audit['analysis_checks']['sensitivity_rows']} 行删一结果。"
                f"最大采样行和偏差 {audit['maxima']['sampler_row_error']:.3g}，"
                f"系数质量残差 {audit['maxima']['mass_error']:.3g}，"
                f"时钟并列 {a['ties']+c['ties']} 次。"
                "归档含主轨迹、两复本消息、可见头部、摘要和整组 Gram。"
                "全部学习器赢家、原始全参数梯度及完整词表行的独立重建需要重放设备计算。"),
               ("在仓库根目录使用 Python 3.11 与 NumPy 运行下列命令。可追加 --tokenizer 和冻结 tokenizer.json 的本机路径逐条解码，"
                "追加 --keep 和新目录路径保留复算结果。"),
               "~~~sh\npython -B projects/generalized-score-centering/experiments/EXP-002/v1.2/verification/replay_run.py --jobs 4\n~~~",
               ("[运行清单](run_manifest.json) · [风险汇总](metrics.csv) · [逐题风险](groups.csv) · "
                "[统计摘要](summary.json) · [重抽](bootstrap.csv) · [删一](sensitivity.csv) · "
                "[独立复算收据](receipt_audit.json) · [工程与运行日志](logs/)")]
    (run/"report.md").write_text("\n\n".join(blocks)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    render(parser.parse_args().run)
