# TASK-043 同权重分数与留一基线的独立核查

2026-12-16 · GPT-6 Codex 独立审查子代理 · 事后对照的公式和数表通过核验

**A32 上普通分数的组二阶矩更大，普通减中心的两端目标均方误差差值均为正。** 证据限于三条训练轨迹和 24 道详细留出题。以真实策略梯度 T1 为目标的排序仍未识别。原 H3、H4 按冻结协议判定。[审查对象](group_evidence.md) · [冻结结果](../runs/RUN-002/result_audit.md)

## 公式和复算

- 核对发布代码，令 $J_{ij}=S_i^\top X_j$，其中 $S$ 为中心分数，$X$ 为普通分数。两个估计量使用同一 learner、同一轨迹和 logits。$c=(R-\bar R)/7$ 给出无偏样本协方差的系数。$D=X-S$ 的 Gram 为 $H_X+H_S-J-J^\top$，交叉矩阵为 $J-H_S$。公共向量在零和系数下抵消。路径相关的 $D$ 即使与奖励协方差为零，也可能产生额外随机误差。若奖励恒定，两种组更新均为零。[梯度与矩阵](../code/gram11.py)
- 在固定题目、参数、回答独立同分布且每条分数仅由自身轨迹决定的条件下，四个互异序号能无偏估计协方差向量的内积。独立计算 35 种互补四四划分，每半用分母 3 构造样本协方差，双向平均。对称性使所有互不相交的有序对组等权，因此与代码中 420 项、另行复算的 1,680 个有序四元组等价。每题只有一个观测。三个计算路径在 72 个详细记录上逐题相符，11 项核对量的最大绝对差低于 $10^{-8}$。[统计代码](group_evidence.py) · [逐题值](group_evidence.json)
- 独立重建每种子的原始题号索引与 5,000 次重抽。四组二阶矩比、拼接余弦、两端风险差、均值偏移平方和方差迹差的合并区间均一致。初始点及匹配 A32 共用 24 道题，原抽样有一次某种子未取到匹配题，有效 4,999 次。其余两组合并有效 5,000 次。区间为事后百分位区间，覆盖给定三条轨迹下的题目变动。

| 参数和题组 | 普通 / 中心二阶矩 | 拼接余弦 | 以中心协方差为目标的 MSE 差 | 以普通协方差为目标的 MSE 差 |
| --- | ---: | ---: | ---: | ---: |
| 初始匹配 | 1.00044 | 0.99992 | +65.84 | +65.38 |
| A32 同题 | 4.31142 | 0.46693 | +4,116,671 | +3,757,021 |
| A32 校准 | 4.76223 | 0.41054 | +3,573,988 | +3,824,505 |
| A32 留出 | 6.35230 | 0.44269 | +9,998,552 | +4,957,926 |

留出 16 道混合题方向余弦均值为 0.51171。表中拼接余弦使用内积总和与两个范数平方和。其余 8 道题的更新为零，保留在均值分母。最大单题贡献中心目标 MSE 总差的 35.38%。仅用跨四微批的四元组重算交叉修正，留出差为 +9,786,743。这项敏感性检查仍需完整组采样满足独立性条件。

## 推断边界和反例

1. 若 $\delta=\mu_X-\mu_S$，以 $\mu_S+\alpha\delta$ 为目标，普通减中心的总体 MSE 差为 $\Delta V+(1-2\alpha)\|\delta\|^2$。两端点中较小的是 $\alpha=1$。估计 $\|\delta\|^2$ 的 U 统计量在校准组为 −125,258，留出组为 +2,520,313，留出归一化区间跨零。保留负估计可避免截断偏差。仅凭二阶矩比无法量化方差降幅。
2. 独立按有序序列遍历 $k=2,3,4,6,7,8$ 的 86,352 个样本组，按有理数计算 18 项风险差，均与计数组合枚举一致。两步 Bernoulli 在每个前缀上对成功相对失败的 log-odds 加同一标量参数。$k=8$ 时对 T2、普通协方差、T1 的 MSE 差依次为 $7/1024,-1/1024,-9/1024$，且 T1 位于 $\alpha=2$。组大小从 3 到 4 时 T1 的差已变号。均匀留一对公共平移的抵消也不能推广到能量留一，固定能量标记的三样本例在平移 $m$ 后产生 $-3m/20$ 偏差。[反例程序](check_targets.py) · [有理数输出](targets.json)
3. 归档包含 192 道留出、24 道详细校准及 24 次初始重放。对 192 道题另用显式排除逐条求留一，并穷举全部 256 种共线符号，验证 106 道混合题均容许两种方向，实际仅 4 道单条与整组排序相反。标量充分条件的下界估计为 +9,807，95% 区间 [−23,841, +42,258]。样本方向补齐受真实模型 Jacobian 和共享前缀额外约束。[逐题记录](holdout.csv)
4. 初始理论重合点仍见约 0.044% 的二阶矩比偏差。BF16 反传、八段 FP32 累积及行为概率舍入会影响测量。FP64 内积的代数核验仅约束组合和归约。此次核验复用了已存 Gram，未重新执行 NPU 反向。证据范围为未裁剪的同权重估计量，实际 SGD 还有随机 token 分母和裁剪。[数值门禁](../runs/RUN-002/result_audit.md)

## 独立的 35 划分复核

在本目录用 Python 3.11 和 NumPy 执行。下列代码仅在最终核对时读取原脚本的估计值。

~~~python
import json
from itertools import combinations
from pathlib import Path
import numpy as np

source = Path("D:/Score_centring/exp002-v11/RUN-002/seeds")
ref = json.loads(Path("group_evidence.json").read_bytes())["detail_rows"]
for split in ("initial", "cal", "hold"):
    estimates = []
    for seed in ("2026121401", "2026121402", "2026121403"):
        for j in range(8):
            path = source / seed / "diagnostics" / split / f"row_{j:03d}.json"
            row = json.loads(path.read_bytes())["data"]
            r = np.array(row["rewards"], float)
            s, x, cross = (np.array(row[k]) for k in ("gram", "raw_gram", "cross_gram"))
            c = (r - r.mean()) / 7
            products = []
            for extra in combinations(range(1, 8), 3):
                left = np.isin(np.arange(8), (0, *extra))
                a = left * (r - r[left].mean()) / 3
                b = (~left) * (r - r[~left].mean()) / 3
                products.append([a @ (h + h.T) @ b / 2 for h in
                                 (cross - s, x + s - cross - cross.T)])
            correction, shift_sq = np.mean(products, axis=0)
            gap = c @ (x - s) @ c - 2 * correction
            v = [c @ s @ c, c @ x @ c, gap, shift_sq, gap - 2 * shift_sq]
            names = ("sc", "raw", "mse_diff", "bias_sq", "raw_target_diff")
            np.testing.assert_allclose(v, [ref[seed][split][j][k] for k in names],
                                       rtol=1e-11, atol=1e-7)
            estimates.append(v)
    sc, raw, mse, bias, other = np.mean(estimates, axis=0)
    print(split, raw / sc, mse, bias, other)
~~~
