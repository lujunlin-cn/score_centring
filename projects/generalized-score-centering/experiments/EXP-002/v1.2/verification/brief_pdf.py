"""Build the four-page v1.2 decision brief from audited cut tables and plots."""
import argparse
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph
from reportlab.lib.utils import ImageReader

from write_report import DEFAULT_RUN, VERSION, change, decision_text, interval, pct, read, stamp, verify_inputs

W, H = A4
PAD = 39
WIDTH = W-2*PAD
INK = "#142E41"
SUB = "#4B6375"
TEAL = "#006C66"
BLUE = "#354FA6"
RULE = "#CFDFE4"
PALE = "#F1F6F8"
ORANGE = "#B6421F"


class Brief:
    def __init__(self, root, regular, bold):
        self.root = root
        pdfmetrics.registerFont(TTFont("Body", str(regular), subfontIndex=0))
        pdfmetrics.registerFont(TTFont("Bold", str(bold), subfontIndex=0))
        self.page = canvas.Canvas(str(root/"report.pdf"), pagesize=A4, pageCompression=1, invariant=1)
        self.page.setTitle("Score Centering | 固定快照下的更新恢复")
        self.page.setAuthor("Generalized Score Centering")
        self.cut = verify_inputs(root)
        self.number = 0
        self.y = 0

    def line(self, x, top, text, size=10, color=INK, font="Body", right=False):
        self.page.setFillColor(HexColor(color))
        self.page.setFont(font, size)
        draw = self.page.drawRightString if right else self.page.drawString
        draw(x, H-top, str(text))

    def rule(self, y):
        self.page.setStrokeColor(HexColor(RULE))
        self.page.setLineWidth(.6)
        self.page.line(PAD, H-y, W-PAD, H-y)

    def rect(self, x, y, width, height, color):
        self.page.setFillColor(HexColor(color))
        self.page.rect(x, H-y-height, width, height, stroke=0, fill=1)

    def begin(self, section, title):
        self.number += 1
        self.page.bookmarkPage(str(self.number))
        self.page.addOutlineEntry(title, str(self.number))
        self.rect(PAD, 28, 4, 13, TEAL)
        self.line(PAD+12, 39, "SCORE CENTERING   /   " + section, 9.5, TEAL, "Bold")
        self.line(W-PAD, 39, "EXP-002   /   v1.2   /   RUN-001", 9, SUB, "Bold", True)
        self.rule(52)
        if pdfmetrics.stringWidth(title, "Bold", 20) > WIDTH:
            raise ValueError("Title too long")
        self.line(PAD, 87, title, 20, INK, "Bold")
        self.y = 104

    def end(self):
        if self.y > H-50:
            raise ValueError(f"Page {self.number} content runs too low at {self.y:.1f}")
        self.rule(H-42)
        self.line(PAD, H-24, f"{self.cut['status']}   /   证据截点 {stamp(self.cut['cut_utc'])} 北京时间", 8.6, SUB)
        self.line(W-PAD, H-24, f"{self.number}  /  4", 9, TEAL, "Bold", True)
        self.page.showPage()

    def paragraph(self, text, *, color=INK, pt=10.4, gap=9):
        style = ParagraphStyle("text", fontName="Body", fontSize=pt, leading=pt*1.62,
                               wordWrap="CJK", textColor=HexColor(color), splitLongWords=False)
        block = Paragraph(escape(text), style)
        _, height = block.wrap(WIDTH, H)
        block.drawOn(self.page, PAD, H-self.y-height)
        self.y += height+gap

    def heading(self, title):
        self.line(PAD, self.y+14, title, 12.4, TEAL, "Bold")
        self.y += 24

    def figures(self, filename, width=None):
        width = width or WIDTH
        image = ImageReader(str(self.root/"figures"/(filename+".png")))
        w, h = image.getSize()
        height = width*h/w
        self.page.drawImage(image, (W-width)/2, H-self.y-height, width=width,
                            height=height, mask="auto")
        self.y += height+8

    def measures(self, entries):
        gap = 9
        per = (WIDTH-2*gap)/3
        for i, (label, value, color) in enumerate(entries):
            x = PAD+i*(per+gap)
            self.rect(x, self.y, per, 56, PALE)
            self.line(x+10, self.y+17, label, 8.8, SUB)
            self.line(x+10, self.y+43, value, 17, color, "Bold")
        self.y += 69

    def grid(self, header, rows, widths, *, height=22, size=9):
        if abs(sum(widths)-1) > 1e-6:
            raise ValueError("Column fractions must sum to one")
        for i, row in enumerate([header, *rows]):
            if len(row) != len(widths):
                raise ValueError("Wrong column count")
            if not i or i % 2 == 0:
                self.rect(PAD, self.y, WIDTH, height, PALE if i else INK)
            x = PAD
            for j, (cell, prop) in enumerate(zip(row, widths)):
                w = WIDTH * prop
                font = "Body" if i and j else "Bold"
                if pdfmetrics.stringWidth(str(cell), font, size) > w-10:
                    raise ValueError(f"Cell too wide {cell}")
                self.line(x+w-6 if j else x+6, self.y+height*.65, cell, size,
                          "#FFFFFF" if not i else INK, font, right=bool(j))
                x += w
            self.y += height
        self.rule(self.y)
        self.y += 12


def build(run, regular, bold):
    summary, audit, diagnostics, num = [
        read(run/(x+".json")) for x in ("summary", "receipt_audit", "diagnostics", "numerical")]
    a, c = diagnostics["cal"], diagnostics["confirm"]
    conf = summary["comparisons"]["confirm"]
    gains = {k: r["gain"] for k, r in conf.items()}
    ctl = c["g_energy"]
    primary = conf["G_vs_MC"]
    complete = summary["status"] == "COMPLETE"
    brief = Brief(run, regular, bold)
    if audit["rows_sha256"] != brief.cut["ordered_rows_sha256"]:
        raise ValueError("Mismatched evidence cuts")
    brief.begin("研究决策", "Qwen3-0.6B 固定快照下的更新恢复")
    brief.paragraph(
        f"确认集已封存 {c['groups']} 题。用公开时钟配对行为模型和学习器的赢家后，"
        f"按单位系数调整的整组误差相对单次 MC {change(gains['G_vs_MC'])}。"
        f"在相同的字节预算下，24 位和 32 位码字相对多编号 MC 的误差分别"
        f"{change(gains['C24_vs_MC24'])}和{change(gains['C32_vs_MC32'])}。")
    brief.measures([("校准与确认合计", f"{audit['groups']} / 120 题", TEAL),
                    ("确认集混合奖励题", f"{c['mixed']} / {c['groups']} 题", BLUE),
                    ("G 对 MC 的误差降幅", pct(gains["G_vs_MC"], 2, True), ORANGE)])
    brief.figures("calibration_gains")
    brief.heading("三份历史快照的独立题组")
    brief.grid(["A32 种子", "确认题", "混合题", "正确回答", "G 对 MC 降幅"],
               [(str(r["seed"]), str(r["observed"])+"/32", str(r["mixed"]),
                 f"{r['correct']}/{r['responses']}", pct(g, 2, True))
                for r, g in zip(summary["coverage"][3:], primary["seed_gains"])],
               [.25, .15, .15, .19, .26])
    if complete:
        status = (f"主终点 95% 分层配对区间为 {interval(primary['ci95'])}，"
                  f"有效重抽 {primary['valid_resamples']:,} 次，种子标准差 {pct(primary['seed_sd'])}。"
                  f"删一种子最低降幅 {pct(min(primary['leave_one_seed']), 2, True)}，"
                  f"删一题范围 {interval(primary['leave_one_group_range'])}。"
                  f"按统计门槛判为 {summary['primary']['statistical_decision']}。")
    else:
        status = (f"尚缺 {96-c['groups']} 道确认题。混合题耗时较长，统计可能受时间截尾影响。"
                  "正式 5,000 次题组重抽要求完整确认集。")
        sealed = [g for g, r in zip(primary["seed_gains"], summary["coverage"][3:]) if r["complete"]]
        if brief.cut["terminal_bundle"] and audit["sealed_seeds"] == 2 and len(sealed) == 2 and max(sealed) < 0:
            status += "两份已完成种子均为负，按已存 Gram 已无法满足至少两个正向种子的条件。"
    brief.paragraph(status+f"含数值审查的主判定为 {summary['primary']['decision']}。")
    brief.paragraph("实验固定行为模型、主回答、奖励与三份 A32 学习器，测量裁剪前完整参数更新相对 L0 的恢复误差。"
                    "本轮参数更新为零，训练收益与同墙钟提速均待直接验证。", color=SUB, pt=9.5)
    brief.end()

    brief.begin("信息预算", "单次抽样、定长码和比例尾的代价")
    brief.paragraph("MC 每个有效位置传 1 个 32 位编号。MC24 和 MC32 把每题预算集中起来，"
                    "按每编号 18 位打包，随机选择部分位置再抽一次。J 还要回传赢家概率，"
                    "TOP32 保留 32 个动作和相应概率。")
    brief.figures("payload_cost", width=485)
    data = audit["phases"]["confirm"]["methods"]
    base = data["MC"]["mse"]
    names = ("MC", "G", "P", "J", "C24", "MC24", "C32", "MC32", "Ptail", "TOP32")
    brief.grid(["确认集", "MSE", "偏差平方估计", "方差估计", "相对 MC 降幅"],
               [(m, f"{data[m]['mse']:,.1f}", f"{data[m]['bias2']:,.1f}",
                 f"{data[m]['variance']:,.1f}", pct(1-data[m]["mse"]/base, 3, True)) for m in names],
               [.14, .22, .22, .20, .22], height=19, size=9.0)
    brief.paragraph(f"行为概率前 32 项平均覆盖 {pct(c['mean_q_head32'], 4)}。TOP32 的误差相对 MC "
                    f"{change(gains['TOP32_vs_MC'], 4)}，载荷为其 96 倍。Ptail 的偏差平方估计占自身 "
                    f"MSE 的 {pct(data['Ptail']['bias2']/data['Ptail']['mse'])}。")
    brief.paragraph("L0 全行重放的误差为零。在全开单纯形、单次统一无偏和有限最坏风险条件下，P 的条件均值唯一，"
                    "协议采用与 MC 相同的确定性解码。偏差平方估计取两个独立复本误差的内积，有限样本下可为负。", color=SUB, pt=9.5)
    brief.end()

    brief.begin("理论与实测", "单位系数 G 的误差分解")
    brief.paragraph("将单次 MC 的整组误差记作 M，单位系数 G 的误差记作 M−H。相对 MC，"
                    "G 增加的误差等于控制项 H 的能量减去 M 和 H 内积的两倍。两项都用 MC 能量归一。")
    brief.measures([("确认集控制项能量", pct(ctl["control_fraction"]), ORANGE),
                    ("交叉项抵消量", pct(ctl["cancellation_fraction"]), TEAL),
                    ("净误差变化", pct(-gains["G_vs_MC"], 2, True), ORANGE)])
    brief.paragraph(f"确认集两侧赢家相同的比例为 {pct(c['matching_winners']/(2*c['tokens']))}。"
                    f"在 {c['mixed']} 道混合题中，单位系数 G 在 {c['wins']['G_vs_MC']} 道题上误差更低。"
                    "编号的一致性无法直接衡量前缀、奖励系数和参数梯度共同决定的整组误差。")
    geom = read(VERSION/"verification/calibration_geometry.json")
    brief.paragraph(f"校准集事后分析给出的共同倍率为 {geom['control']['mse']['optimal_coefficient']:.5f}。"
                    f"按另外两个校准种子的方差选倍率，留出种子合并降幅为 {pct(geom['held_gain'])}。"
                    "正式 G 使用原定单位系数。")
    brief.figures("finite_certificate", width=487)
    brief.heading("理论范围与论文选择")
    brief.paragraph(f"有限词表证书的十组界限已复算。定长码上界按半径选系数，真机码字的系数固定。"
                    f"确认集学习器最大概率均值为 {c['mean_p_max']:.4f}，远高于均匀参考。"
                    "同预算对照还可对部分前缀多抽一次。论文主张应限定接口、预算与分布条件。")
    brief.paragraph("固定学习器与分数表，仅知去编号的两两统计，且在观测辅助随机性前选择两个系数时，"
                    "相对知道真实环境的同族最优常数，最坏遗憾除以 MC 风险可趋于 1/4。该构造需要重复概率与分数值，绝对风险趋零。"
                    "详见 verification/geometry_review.md。", color=SUB, pt=9.5)
    brief.end()

    brief.begin("复核与成本", "全参数测量如何复算")
    brief.paragraph(f"单机 6 张昇腾 910B2 分为三对，每对处理一个学习器。已封存 {audit['responses']:,} 条回答、"
                    f"{audit['tokens']:,} 个有效位置、{a['gradient_directions']+c['gradient_directions']:,} 个整组反向方向。"
                    "每题四个微批，八段反向、FP32 累积、FP64 全参数 Gram。")
    brief.figures("calibration_runtime", width=478)
    brief.heading("证据边界与决策门槛")
    zero = num["observed"]["confirm"]["overall"]["to_zero"]
    boundary = decision_text(num) if complete else (
        f"确认集点估计触及零所需的最不利相对向量扰动约为 {pct(zero['relative_vector'])}，"
        f"相对能量扰动约为 {pct(zero['relative_energy'])}。")
    brief.paragraph(boundary + "工程题奖励全零，显式模拟系数只用于验证反传。"
                    f"该题直接法与差分法的归一化差异为 {num['gate']['contrast_mc_relative']:.7f}，"
                    "正式题的 BF16 误差上界仍未知。")
    brief.paragraph("支持预期实用量级需 95% 下端高于 5%，至少两个种子为正，逐个删种子后均为正。"
                    "上端低于零指向反向。另需每种子至少 8 道混合题、至少 4,750 次有效重抽与数值稳定。")
    brief.heading("归档内容")
    brief.paragraph(f"独立程序核对 {audit['analysis_checks']['risk_entries']:,} 条风险记录及原始载荷、题号、"
                    "回答、奖励、辅助码字和已存 Gram。原始雅可比及全量行为概率行的复核仍需设备重放。"
                    "代码、归档包、冻结配置与哈希见 RUN-001 下的 evidence、execution_freeze.json 和 run_manifest.json。")
    brief.paragraph("在 v1.2 目录执行下方命令。逐条解码可追加 --tokenizer 和冻结 tokenizer.json 的本机路径。", pt=9.5, color=SUB)
    brief.rect(PAD, brief.y, WIDTH, 28, PALE)
    brief.line(PAD+10, brief.y+18, "python -B verification/replay_run.py --jobs 4", 10, TEAL, "Bold")
    brief.y += 30
    brief.end()
    brief.page.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--regular", type=Path, default=Path("C:/Windows/Fonts/msyh.ttc"))
    parser.add_argument("--bold", type=Path, default=Path("C:/Windows/Fonts/msyhbd.ttc"))
    build(**vars(parser.parse_args()))
