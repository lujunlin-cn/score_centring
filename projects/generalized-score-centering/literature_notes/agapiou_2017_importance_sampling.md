# 自归一化抽样的有限样本误差

S. Agapiou、O. Papaspiliopoulos、D. Sanz-Alonso、A. M. Stuart。*Importance Sampling: Intrinsic Dimension and Computational Cost*，arXiv 1511.06196v3。 [原文](../references/papers/agapiou_2017_importance_sampling.pdf)

- **问题及证据。** 第 9 页 §2.2，式 (2.2)、定理 2.1 以密度比的二阶矩 $\rho$ 控制有界检验函数在自归一化重要性抽样下的偏差和均方误差。$|\varphi|\le1$ 时均方误差上界为 $4\rho/n$。
- **在本项目的代入。** 用 $F/E F$ 倾斜同题回答分布，取 $\varphi=2R-1$，则 $E[(B_F-b_*)^2]\le\rho/n$，$\rho=E[F^2]/(EF)^2$。这是对标量基线拟合误差的推论。要求 $F>0$、四阶分数矩有限及同伴独立。
- **限制。** 各留一估计器共享同伴。仅有该上界不能直接得出完整更新方差的排序。当 $\rho/n$ 大于一时二值奖励的平凡界已足够紧，引用大样本误差阶来选择本批纯基线会过度延伸。
