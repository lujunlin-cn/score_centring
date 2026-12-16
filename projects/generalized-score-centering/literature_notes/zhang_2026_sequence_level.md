# 序列权重决定需要中心化的量

Ruixiang Zhang，*Sequence-Level Score Centering Stabilizes Off-Policy LLM Reinforcement Learning*，arXiv:2612.02448v1，2026-12-01。本轮重点核对第 5–6、18–20、23 页。[原件](../references/papers/zhang_2026_sequence_level.pdf)

- 式 (5)–(9) 和定理 1 处理考虑整条序列权重的中心化。若权重由未来决定，仅校正未加权的当前分数通常不足。平均为一的逐步比率和可选停止可使条件中心可计算。
- 第 19–20 页推论 1、命题 2 讨论停止、不同符号和幂次构造的端点。按实际 token 总数归一引入随机分母。附录 B.2 还用到采中动作的真实概率，解释了日志中只有 top-k 与额外保留已采概率的差异。
- 项目的目标谱、权重次序、随机分母限制需引用该文。当前同点普通和居中比较以固定除数度量，直接外推到有裁剪的真实轨迹训练需要独立证据。[原稿猜想 7 的核对](../experiments/EXP-002/v1.1/review/original_claims.md)
