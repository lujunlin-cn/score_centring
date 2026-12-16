# 均匀组相对梯度的二阶 U 统计量表示

Hongyi Zhou、Kai Ye、Erhan Xu、Jin Zhu、Ying Yang、Shijin Gong、Chengchun Shi。*Demystifying Group Relative Policy Optimization: Its Policy Gradient is a U-Statistic*。本次核对 arXiv 2603.01162v3，2026-03-22。证据范围为理论章节和证明。 [原文](../references/papers/zhou_2026_grpo_u_statistic.pdf)

- **目标与方法。** 同一问题条件独立采样下，无标准差缩放的均匀留一策略梯度可写成所有无序对上的对称核平均。核为 $\frac12(S_i-S_j)(R_i-R_j)$。第 12 页引理 1 式 (5)–(6)，第 13 页定理 2 式 (7)。
- **证据。** 有界奖励下，首阶项对应知道条件期望奖励的基线，余项相对于分数二阶矩是 $O(G^{-2})$。第 13 页式 (7) 只陈述阶。精确有限组系数另见 [Gong 等](gong_2026_u_statistics.md)。
- **对项目的限制。** 均匀留一及其二阶核已经有证明。以分数能量拟合基线时，每条的随机分母涉及其他所有回答。除非权重恒定，原二阶核表达不能直接代入。该文的误差率也不足以判定 $K=8$ 时两种基线谁更优。训练数值未在本项目复现。
