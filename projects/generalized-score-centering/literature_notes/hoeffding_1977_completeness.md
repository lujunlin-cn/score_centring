# 对称无偏估计量的表示早已有直接定理

Wassily Hoeffding. *Some Incomplete and Boundedly Complete Families of Distributions*. The Annals of Statistics 5(2), 278–291, 1977. DOI 10.1214/aos/1176343795。2026-12-16 核对再版扫描件的原刊第 278、279 页，分别含式 (1.1)、式 (1.2) 及定理 1A。证据限这两页。[原刊记录](https://doi.org/10.1214/aos/1176343795) · [两页扫描件](https://page-one.springer.com/pdf/preview/10.1007/978-1-4612-0865-5_39#page=2)

**原问题。** 观测独立同分布，分布族满足一组指定矩。对于包含相应全部有限支撑律的凸族，定理 1A 刻画期望对全族为零的对称核。定理将核写成逐样本中心化矩函数乘只看同伴的对称函数之和。原页 279 亦回顾无矩约束时的对称完备性。

**精确对应。** 在本项目令矩函数为 $X_j$，已知均值全为零。令核为 $G_\ell-K^{-1}\sum_iR_i X_{i,\ell}$。逐输出坐标使用定理 1A，第 (1.2) 式的同伴函数排列成矩阵，乘 $-K$ 即得[组估计器刻画](../experiments/EXP-002/v1.1/review/group_rigidity.md)命题一。未知公共中心、对所有有限支撑联合律估计协方差时，样本协方差的唯一性直接来自无矩约束的完备性。两个结论作为文献基础。

**另一条留一表示。** Jann Spiess，*Optimal Estimation when Researcher and Social Preferences are Misaligned*，2017-12-08 作者稿，§5.1 第 28–29 页引理 1。已知 Bernoulli 指派概率、对潜在结果表无偏的估计器也具有留一回归调整形式。该文采用固定潜在结果表的随机分配，Hoeffding 的乘积族更直接。本项目对该作者稿只核对上述段落。[作者稿](https://economics.sas.upenn.edu/sites/default/files/filevault/event_papers/spiess_jmp.pdf#page=28)

**未决项。** 只向同伴基线提供奖励和能量，用公共偏移的一阶免疫来筛选规则，需使用额外的观测限制及零均值嵌入。其增量应针对实际中心偏差的后果进行评价。固定 Qwen3 参数点所产生的单一分布不构成上述定理中的大族。

核验时两页扫描件与 Spiess 作者稿的 SHA-256 依次为 0cc606cacbb51b8755896f2347de1b0cdd751bb1cd64ee9688cf2eda8e551e43 和 b96263ba770a8cb3cca9ef4a9c6b15267e393f40fa64fbb888f05a5dc684c97a。
