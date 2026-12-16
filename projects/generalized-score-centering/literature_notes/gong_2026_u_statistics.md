# 同题均匀留一的精确有限组误差

Shijin Gong、Kai Ye、Victor Chernozhukov、Xinyu Zhang、Chengchun Shi。*U-Statistics-Powered LLM Reasoning*。本次核对 arXiv 2611.33064v1，2026-11-24。证据范围为主要估计量和附录 A.1。 [原文](../references/papers/gong_2026_u_statistics.pdf)

- **问题。** 区分不同问题和同题不同回答的采样误差，并用于分配组大小。附录 A.1 第 26–28 页式 (A.1)、(A.2)、(A.5)–(A.9) 在固定提示下将留一估计量写为二阶 U 统计量。
- **可复用结论。** 对同题独立同分布的零均值分数，令 $m=E\|S\|^2$、$\mu=E[RS]$。均匀留一相对已知均奖基线增加的误差为 $[m\operatorname{Var}(R)+\|\mu\|^2]/[K(K-1)]$。式 (A.9) 是精确的条件误差，式 (A.1) 给出系数。与 [Han 和 Hu](han_2026_baselines_sc.md) 的命题 9 完全一致。
- **差异。** 这里的已知均奖与已知能量加权最优常数通常不同。回答间的项由一种特定基线推得。能量加权的留一分母是随机量，仅由上述系数不能恢复。本文结果可作为理论必须还原的特例。作者训练结果未复现。
