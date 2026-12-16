# 双重控制变量与向量估计器的最优混合

Michalis K. Titsias、Jiaxin Shi。*Double Control Variates for Gradient Estimation in Discrete Latent Variable Models*。本次核对 arXiv 2111.05300v3，2022-06-04。 [原文](../references/papers/titsias_2022_double_control.pdf)

- **问题与证据。** 第 2 页命题 1 和附录 A.1 第 11 页式 (13) 及后续证明，把 RLOO 写为均奖已知估计器加正交残差。额外的零均值控制变量可以削减估计误差。
- **重合。** 第 12 页附录 A.4 式 (16) 后给出 $K=2$ 时向量控制变量最优系数为期望内积除以期望平方范数。项目按全参数内积拟合一维系数的配方步骤属于这一常用构造。
- **边界。** 该控制变量来自离散潜变量的梯度信息。其最优系数依赖联合矩。仅知奖励、中心分数能量和梯度均值时，需先解对所有相容分布的最坏情形。$K=2$ 的两种纯留一基线在项目中恒等，无法直接迁移文中的收益数字。
